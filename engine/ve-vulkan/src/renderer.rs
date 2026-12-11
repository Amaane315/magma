use ash::vk;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use ve_hal::timer::{read_ticks, ticks_to_ns};

pub struct TelemetryShared {
    pub frame_count: AtomicU64,
    pub last_frame_ns: AtomicU64,
    pub pinned_core: AtomicU64,
}

impl Default for TelemetryShared {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryShared {
    pub fn new() -> Self {
        Self {
            frame_count: AtomicU64::new(0),
            last_frame_ns: AtomicU64::new(0),
            pinned_core: AtomicU64::new(0),
        }
    }
}

pub fn run_m0_loop(
    native_window: *mut c_void,
    width: u32,
    height: u32,
    big_core_id: usize,
    stop: Arc<AtomicBool>,
    telemetry: Arc<TelemetryShared>,
) -> Result<(), String> {
    ve_hal::cpu::pin_current_thread(big_core_id);
    telemetry.pinned_core.store(big_core_id as u64, Ordering::Relaxed);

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

    let q_props = unsafe { instance.get_physical_device_queue_family_properties(pdevice) };
    let q_family = q_props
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
        .map(|(idx, _)| idx as u32)
        .ok_or("No graphics+present queue")?;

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
        views.push(view);
        fbs.push(fb);
    }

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
        .command_buffer_count(1);
    let cmd = unsafe {
        device
            .allocate_command_buffers(&alloc_ci)
            .map_err(|e| format!("allocate_command_buffers err={}", e.as_raw()))?[0]
    };

    let sem_ci = vk::SemaphoreCreateInfo::default();
    let img_avail = unsafe {
        device
            .create_semaphore(&sem_ci, None)
            .map_err(|e| format!("create_semaphore err={}", e.as_raw()))?
    };
    let render_done = unsafe {
        device
            .create_semaphore(&sem_ci, None)
            .map_err(|e| format!("create_semaphore err={}", e.as_raw()))?
    };
    let fence_ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
    let in_flight = unsafe {
        device
            .create_fence(&fence_ci, None)
            .map_err(|e| format!("create_fence err={}", e.as_raw()))?
    };

    let mut frame_idx: u64 = 0;
    while !stop.load(Ordering::Relaxed) {
        let t0 = read_ticks();
        unsafe {
            let _ = device.wait_for_fences(&[in_flight], true, u64::MAX);
            let _ = device.reset_fences(&[in_flight]);
        }

        let (idx, _) = match unsafe {
            swapchain_loader.acquire_next_image(swapchain, u64::MAX, img_avail, vk::Fence::null())
        } {
            Ok(v) => v,
            Err(_) => break,
        };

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
            let _ = device.end_command_buffer(cmd);

            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [render_done];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            let _ = device.queue_submit(queue, &submit, in_flight);

            let swapchains = [swapchain];
            let indices = [idx];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            if swapchain_loader.queue_present(queue, &present).is_err() {
                break;
            }
        }

        let t1 = read_ticks();
        frame_idx += 1;
        telemetry.frame_count.store(frame_idx, Ordering::Relaxed);
        telemetry
            .last_frame_ns
            .store(ticks_to_ns(t1.saturating_sub(t0)), Ordering::Relaxed);
    }

    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_fence(in_flight, None);
        device.destroy_semaphore(render_done, None);
        device.destroy_semaphore(img_avail, None);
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
