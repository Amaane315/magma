use ash::vk;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use ve_diag::{FpsMonitor, FrameSample, KLevel, klog};
use ve_hal::adpf::{AdpfSession, current_tid};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const MAX_FRAMES_IN_FLIGHT: usize = 2;

pub fn run_m1_loop(
    native_window: *mut c_void,
    width: u32,
    height: u32,
    big_core_id: usize,
    stop: Arc<AtomicBool>,
    fps: Arc<FpsMonitor>,
) -> Result<(), String> {
    let pinned = ve_hal::cpu::pin_current_thread(big_core_id);
    let tid = current_tid();
    let adpf = AdpfSession::start(&[tid], 16_666_667);
    fps.set_render_context(big_core_id, adpf.is_some());
    klog::log(
        KLevel::Info,
        "VULKAN",
        &format!(
            "Render thread C{big_core_id} (pin={pinned}, tid={tid}, ADPF={}) surface={width}x{height}",
            adpf.is_some()
        ),
    );

    let entry = unsafe { ash::Entry::load().map_err(|e| format!("Entry::load: {e}"))? };
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"Magma")
        .engine_name(c"Tensomic-Magma")
        .api_version(vk::API_VERSION_1_1);

    let instance_exts = [
        ash::khr::surface::NAME.as_ptr(),
        ash::khr::android_surface::NAME.as_ptr(),
    ];
    let instance_ci = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&instance_exts);

    let instance = unsafe {
        entry
            .create_instance(&instance_ci, None)
            .map_err(|e| format!("create_instance err={}", e.as_raw()))?
    };

    let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
    let android_surface = ash::khr::android_surface::Instance::new(&entry, &instance);

    let surface_ci = vk::AndroidSurfaceCreateInfoKHR::default().window(native_window);
    let surface = unsafe {
        android_surface
            .create_android_surface(&surface_ci, None)
            .map_err(|e| format!("create_android_surface err={}", e.as_raw()))?
    };

    let pdevices = unsafe {
        instance
            .enumerate_physical_devices()
            .map_err(|e| format!("enumerate_physical_devices err={}", e.as_raw()))?
    };
    let pdevice = *pdevices.first().ok_or("No GPU")?;
    let pdev_props = unsafe { instance.get_physical_device_properties(pdevice) };
    let timestamp_period = pdev_props.limits.timestamp_period as f64;

    let q_props = unsafe { instance.get_physical_device_queue_family_properties(pdevice) };
    let (q_family, ts_valid_bits) = q_props
        .iter()
        .enumerate()
        .find(|(idx, q)| {
            q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && unsafe {
                    surface_loader
                        .get_physical_device_surface_support(pdevice, *idx as u32, surface)
                        .unwrap_or(false)
                }
        })
        .map(|(idx, q)| (idx as u32, q.timestamp_valid_bits))
        .ok_or("No graphics+present queue")?;

    let use_gpu_ts = ts_valid_bits > 0 && timestamp_period > 0.0;
    klog::log(
        KLevel::Info,
        "VULKAN",
        &format!("Q={q_family} | InFlight={MAX_FRAMES_IN_FLIGHT} | GPU-TS={use_gpu_ts} ({timestamp_period:.2}ns)"),
    );

    let priorities = [1.0f32];
    let q_ci = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(q_family)
        .queue_priorities(&priorities)];
    let dev_exts = [ash::khr::swapchain::NAME.as_ptr()];
    let dev_ci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&q_ci)
        .enabled_extension_names(&dev_exts);

    let device = unsafe {
        instance
            .create_device(pdevice, &dev_ci, None)
            .map_err(|e| format!("create_device err={}", e.as_raw()))?
    };
    let queue = unsafe { device.get_device_queue(q_family, 0) };
    let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

    let caps = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(pdevice, surface)
            .map_err(|e| format!("surface_caps err={}", e.as_raw()))?
    };
    let formats = unsafe {
        surface_loader
            .get_physical_device_surface_formats(pdevice, surface)
            .map_err(|e| format!("surface_formats err={}", e.as_raw()))?
    };
    let format = formats
        .iter()
        .copied()
        .find(|f| f.format == vk::Format::R8G8B8A8_UNORM)
        .unwrap_or(formats[0]);

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let mut image_count = caps.min_image_count.max(3);
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let composite_alpha = if caps
        .supported_composite_alpha
        .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
    {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    } else {
        vk::CompositeAlphaFlagsKHR::INHERIT
    };

    let swapchain_ci = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true);

    let swapchain = unsafe {
        swapchain_loader
            .create_swapchain(&swapchain_ci, None)
            .map_err(|e| format!("create_swapchain err={}", e.as_raw()))?
    };
    let images = unsafe {
        swapchain_loader
            .get_swapchain_images(swapchain)
            .map_err(|e| format!("get_swapchain_images err={}", e.as_raw()))?
    };
    klog::log(
        KLevel::Info,
        "SWAPCHN",
        &format!("Created {}x{} x{} FIFO fmt={}", extent.width, extent.height, images.len(), format.format.as_raw()),
    );

    let attachment = [vk::AttachmentDescription::default()
        .format(format.format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];

    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)];
    let rp_ci = vk::RenderPassCreateInfo::default()
        .attachments(&attachment)
        .subpasses(&subpass);
    let render_pass = unsafe {
        device
            .create_render_pass(&rp_ci, None)
            .map_err(|e| format!("create_render_pass err={}", e.as_raw()))?
    };

    let mut views = Vec::with_capacity(images.len());
    let mut fbs = Vec::with_capacity(images.len());
    let mut render_done_sems = Vec::with_capacity(images.len());
    let sem_ci = vk::SemaphoreCreateInfo::default();

    for &img in &images {
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe {
            device
                .create_image_view(&view_ci, None)
                .map_err(|e| format!("create_image_view err={}", e.as_raw()))?
        };
        let att = [view];
        let fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&att)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let fb = unsafe {
            device
                .create_framebuffer(&fb_ci, None)
                .map_err(|e| format!("create_framebuffer err={}", e.as_raw()))?
        };
        let rsem = unsafe {
            device
                .create_semaphore(&sem_ci, None)
                .map_err(|e| format!("create_semaphore err={}", e.as_raw()))?
        };
        views.push(view);
        fbs.push(fb);
        render_done_sems.push(rsem);
    }

    let ts_pool = if use_gpu_ts {
        let qp_ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count((MAX_FRAMES_IN_FLIGHT * 2) as u32);
        unsafe { device.create_query_pool(&qp_ci, None).ok() }
    } else {
        None
    };

    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(q_family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let cmd_pool = unsafe {
        device
            .create_command_pool(&pool_ci, None)
            .map_err(|e| format!("create_command_pool err={}", e.as_raw()))?
    };
    let alloc_ci = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
    let cmds = unsafe {
        device
            .allocate_command_buffers(&alloc_ci)
            .map_err(|e| format!("allocate_command_buffers err={}", e.as_raw()))?
    };

    let mut img_avail_sems = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    let mut in_flight_fences = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    let fence_ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        img_avail_sems.push(unsafe {
            device
                .create_semaphore(&sem_ci, None)
                .map_err(|e| format!("create_semaphore err={}", e.as_raw()))?
        });
        in_flight_fences.push(unsafe {
            device
                .create_fence(&fence_ci, None)
                .map_err(|e| format!("create_fence err={}", e.as_raw()))?
        });
    }

    let mut frame_idx: u64 = 0;
    let mut slot: usize = 0;
    let mut prev_frame_ticks = read_ticks();
    let mut last_gpu_hw_ns: u64 = 0;

    while !stop.load(Ordering::Relaxed) {
        let fence = in_flight_fences[slot];
        let img_avail = img_avail_sems[slot];
        let cmd = cmds[slot];
        let q_base = (slot * 2) as u32;

        unsafe {
            let _ = device.wait_for_fences(&[fence], true, u64::MAX);
            let _ = device.reset_fences(&[fence]);
        }

        // Read completed hardware GPU timestamp for this completed slot (zero stall)
        if frame_idx >= MAX_FRAMES_IN_FLIGHT as u64 {
            if let Some(qp) = ts_pool {
                let mut raw_ts = [0u64; 2];
                let ok = unsafe {
                    device.get_query_pool_results(
                        qp,
                        q_base,
                        &mut raw_ts,
                        vk::QueryResultFlags::TYPE_64,
                    )
                };
                if ok.is_ok() && raw_ts[1] >= raw_ts[0] {
                    last_gpu_hw_ns = ((raw_ts[1] - raw_ts[0]) as f64 * timestamp_period) as u64;
                }
            }
        }

        let t_acq0 = read_ticks();
        let (idx, suboptimal) = match unsafe {
            swapchain_loader.acquire_next_image(swapchain, u64::MAX, img_avail, vk::Fence::null())
        } {
            Ok(v) => v,
            Err(e) => {
                fps.record_flicker(&format!("acquire_next_image err={}", e.as_raw()));
                break;
            }
        };
        let t_acq1 = read_ticks();
        if suboptimal {
            fps.record_flicker("acquire SUBOPTIMAL_KHR");
        }

        let render_done = render_done_sems[idx as usize];

        let t_rec0 = read_ticks();
        let pulse = ((frame_idx % 120) as f32 / 120.0) * 0.14;
        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.09 + pulse, 0.03 + (pulse * 0.35), 0.03, 1.0],
            },
        }];

        unsafe {
            let _ = device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty());
            let _ = device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            );
            if let Some(qp) = ts_pool {
                device.cmd_reset_query_pool(cmd, qp, q_base, 2);
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, q_base);
            }

            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(fbs[idx as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clear);
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            device.cmd_end_render_pass(cmd);

            if let Some(qp) = ts_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, q_base + 1);
            }
            let _ = device.end_command_buffer(cmd);

            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [render_done];
            let sub_cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&sub_cmds)
                .signal_semaphores(&sig_sems)];
            if let Err(e) = device.queue_submit(queue, &submit, fence) {
                klog::log(KLevel::Err, "VULKAN", &format!("queue_submit err={}", e.as_raw()));
                break;
            }
        }
        let t_rec1 = read_ticks();

        let t_pres0 = read_ticks();
        let wait_present = [render_done];
        let swapchains = [swapchain];
        let indices = [idx];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_present)
            .swapchains(&swapchains)
            .image_indices(&indices);
        match unsafe { swapchain_loader.queue_present(queue, &present) } {
            Ok(sub) if sub => fps.record_flicker("queue_present SUBOPTIMAL_KHR"),
            Ok(_) => {}
            Err(e) => {
                fps.record_flicker(&format!("queue_present err={}", e.as_raw()));
                break;
            }
        }
        let t_pres1 = read_ticks();

        // Report active work duration (excluding VSync acquire wait) to Android ADPF
        if let Some(ref hint) = adpf {
            let active_work_ns = ticks_to_ns(t_pres1.saturating_sub(t_acq1)).max(100_000);
            hint.report_work_ns(active_work_ns as i64);
        }

        let total_ns = ticks_to_ns(t_pres1.saturating_sub(prev_frame_ticks));
        prev_frame_ticks = t_pres1;

        fps.push_frame(FrameSample {
            total_ns,
            cpu_rec_ns: ticks_to_ns(t_rec1.saturating_sub(t_rec0)),
            acq_wait_ns: ticks_to_ns(t_acq1.saturating_sub(t_acq0)),
            gpu_hw_ns: last_gpu_hw_ns,
            pres_ns: ticks_to_ns(t_pres1.saturating_sub(t_pres0)),
        });

        frame_idx += 1;
        slot = (slot + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    klog::log(KLevel::Info, "VULKAN", &format!("Loop stopped cleanly after {frame_idx} frames"));

    unsafe {
        let _ = device.device_wait_idle();
        if let Some(qp) = ts_pool {
            device.destroy_query_pool(qp, None);
        }
        for f in in_flight_fences {
            device.destroy_fence(f, None);
        }
        for s in img_avail_sems {
            device.destroy_semaphore(s, None);
        }
        for s in render_done_sems {
            device.destroy_semaphore(s, None);
        }
        device.destroy_command_pool(cmd_pool, None);
        for fb in fbs {
            device.destroy_framebuffer(fb, None);
        }
        for v in views {
            device.destroy_image_view(v, None);
        }
        device.destroy_render_pass(render_pass, None);
        swapchain_loader.destroy_swapchain(swapchain, None);
        device.destroy_device(None);
        surface_loader.destroy_surface(surface, None);
        instance.destroy_instance(None);
    }

    Ok(())
}
