use crate::choreographer::ChoreographerPacer;
use crate::ui::{MAX_UI_QUADS, TimelineState, UiPushConstants, UiQuad};
use crate::video_pass::{VideoPushConstants, VideoVulkanPass};
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use ve_diag::{FpsMonitor, FrameSample, KLevel, VideoTelemetry, klog};
use ve_hal::adpf::{AdpfSession, current_tid};
use ve_hal::timer::{read_ticks, ticks_to_ns};
use ve_media::DecodedVideoFrame;

const MAX_FRAMES_IN_FLIGHT: usize = 2;

const SDF_VERT_SPV: &[u8] = include_bytes!("../shaders/sdf_ui_vert.spv");
const SDF_FRAG_SPV: &[u8] = include_bytes!("../shaders/sdf_ui_frag.spv");

fn bytes_to_spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Some(i);
        }
    }
    None
}

fn transform_mode_and_name(t: vk::SurfaceTransformFlagsKHR) -> (u32, &'static str) {
    if t.contains(vk::SurfaceTransformFlagsKHR::ROTATE_90) {
        (1, "ROTATE_90")
    } else if t.contains(vk::SurfaceTransformFlagsKHR::ROTATE_180) {
        (2, "ROTATE_180")
    } else if t.contains(vk::SurfaceTransformFlagsKHR::ROTATE_270) {
        (3, "ROTATE_270")
    } else {
        (0, "IDENTITY")
    }
}

struct SwapchainBundle {
    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    logical_w: u32,
    logical_h: u32,
    pre_rot_mode: u32,
    views: Vec<vk::ImageView>,
    fbs: Vec<vk::Framebuffer>,
    render_done_sems: Vec<vk::Semaphore>,
}

#[allow(clippy::too_many_arguments)]
fn build_swapchain_bundle(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    device: &ash::Device,
    pdevice: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    format: vk::SurfaceFormatKHR,
    render_pass: vk::RenderPass,
    fallback_logical_w: u32,
    fallback_logical_h: u32,
    old_swapchain: vk::SwapchainKHR,
    pinned: bool,
) -> Result<SwapchainBundle, String> {
    let caps = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(pdevice, surface)
            .map_err(|e| format!("surface_caps err={}", e.as_raw()))?
    };
    let (pre_rot_mode, pre_rot_name) = transform_mode_and_name(caps.current_transform);

    let (logical_w, logical_h) = if caps.current_extent.width != u32::MAX
        && caps.current_extent.width > 0
        && caps.current_extent.height > 0
    {
        (caps.current_extent.width, caps.current_extent.height)
    } else {
        (fallback_logical_w.max(1), fallback_logical_h.max(1))
    };

    let (raw_w, raw_h) = if pre_rot_mode == 1 || pre_rot_mode == 3 {
        (logical_h, logical_w)
    } else {
        (logical_w, logical_h)
    };
    let extent = vk::Extent2D {
        width: raw_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: raw_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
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
        .clipped(true)
        .old_swapchain(old_swapchain);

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

    klog::log(
        KLevel::Info,
        "SWAPCHN",
        &format!(
            "Logical={}x{} -> Phys={}x{} x{} PreRot={} (pin={pinned}) HWC-Direct",
            logical_w,
            logical_h,
            extent.width,
            extent.height,
            images.len(),
            pre_rot_name
        ),
    );

    Ok(SwapchainBundle {
        swapchain,
        extent,
        logical_w,
        logical_h,
        pre_rot_mode,
        views,
        fbs,
        render_done_sems,
    })
}

fn destroy_swapchain_bundle(
    swapchain_loader: &ash::khr::swapchain::Device,
    device: &ash::Device,
    b: SwapchainBundle,
) {
    unsafe {
        for s in b.render_done_sems {
            device.destroy_semaphore(s, None);
        }
        for fb in b.fbs {
            device.destroy_framebuffer(fb, None);
        }
        for v in b.views {
            device.destroy_image_view(v, None);
        }
        swapchain_loader.destroy_swapchain(b.swapchain, None);
    }
}

pub fn run_m2_loop(
    native_window: *mut c_void,
    logical_width: u32,
    logical_height: u32,
    big_core_id: usize,
    little_core_id: usize,
    stop: Arc<AtomicBool>,
    fps: Arc<FpsMonitor>,
    timeline: Arc<TimelineState>,
) -> Result<(), String> {
    klog::set_thread_name("magma-vk");
    let pinned = ve_hal::cpu::pin_big_cluster(big_core_id);
    let tid = current_tid();
    let adpf = match AdpfSession::start_diag(&[tid], 16_666_667) {
        Ok(s) => {
            klog::log(KLevel::Info, "ADPF", &format!("Session ACTIVE on tid={tid}"));
            Some(s)
        }
        Err(reason) => {
            klog::log(KLevel::Info, "ADPF", &format!("Unavailable ({reason}) — Big-Core C{big_core_id} pinned"));
            None
        }
    };
    fps.set_render_context(big_core_id, little_core_id, adpf.is_some());

    let mut pacer = match ChoreographerPacer::init_on_current_thread() {
        Ok(p) => {
            klog::log(KLevel::Info, "VSYNC", "AChoreographer hardware VSync pacer ACTIVE");
            Some(p)
        }
        Err(reason) => {
            klog::log(KLevel::Warn, "VSYNC", &format!("AChoreographer fallback ({reason}) -> FIFO"));
            None
        }
    };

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
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };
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

    let avail_exts = unsafe {
        instance
            .enumerate_device_extension_properties(pdevice)
            .unwrap_or_default()
    };
    let has_dev_ext = |target: &str| -> bool {
        avail_exts.iter().any(|e| {
            unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy() == target
        })
    };
    let ahb_supported = has_dev_ext("VK_ANDROID_external_memory_android_hardware_buffer");
    let foreign_supported = has_dev_ext("VK_EXT_queue_family_foreign");

    let mut dev_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
    if ahb_supported {
        dev_exts.push(ash::android::external_memory_android_hardware_buffer::NAME.as_ptr());
    }
    if foreign_supported {
        dev_exts.push(c"VK_EXT_queue_family_foreign".as_ptr());
    }

    let mut ycbcr_feat =
        vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);

    let priorities = [1.0f32];
    let q_ci = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(q_family)
        .queue_priorities(&priorities)];
    let mut dev_ci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&q_ci)
        .enabled_extension_names(&dev_exts);
    if ahb_supported {
        dev_ci = dev_ci.push_next(&mut ycbcr_feat);
    }

    let device = unsafe {
        instance
            .create_device(pdevice, &dev_ci, None)
            .map_err(|e| format!("create_device err={}", e.as_raw()))?
    };
    klog::log(
        KLevel::Info,
        "VK-VID",
        &format!("Device AHB-ZeroCopy={ahb_supported} ForeignQ={foreign_supported}"),
    );
    let queue = unsafe { device.get_device_queue(q_family, 0) };
    let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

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

    let mut sc = build_swapchain_bundle(
        &surface_loader,
        &swapchain_loader,
        &device,
        pdevice,
        surface,
        format,
        render_pass,
        logical_width,
        logical_height,
        vk::SwapchainKHR::null(),
        pinned,
    )?;

    let vert_words = bytes_to_spv_words(SDF_VERT_SPV);
    let frag_words = bytes_to_spv_words(SDF_FRAG_SPV);
    let vert_mod = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_words), None)
            .map_err(|e| format!("vert_mod err={}", e.as_raw()))?
    };
    let frag_mod = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_words), None)
            .map_err(|e| format!("frag_mod err={}", e.as_raw()))?
    };

    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: core::mem::size_of::<UiPushConstants>() as u32,
    }];
    let pipe_layout = unsafe {
        device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges),
                None,
            )
            .map_err(|e| format!("pipeline_layout err={}", e.as_raw()))?
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(c"main"),
    ];

    let v_bind = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: core::mem::size_of::<UiQuad>() as u32,
        input_rate: vk::VertexInputRate::INSTANCE,
    }];
    let v_attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 16,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 32,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 48,
        },
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&v_bind)
        .vertex_attribute_descriptions(&v_attrs);
    let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);

    let pipe_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_asm)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(pipe_layout)
        .render_pass(render_pass)
        .subpass(0)];

    let sdf_pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
            .map_err(|(_, e)| format!("create_graphics_pipelines err={}", e.as_raw()))?[0]
    };
    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }

    let slot_bytes = (MAX_UI_QUADS * core::mem::size_of::<UiQuad>()) as vk::DeviceSize;
    let total_vbuf_bytes = slot_bytes * (MAX_FRAMES_IN_FLIGHT as vk::DeviceSize);
    let vbuf = unsafe {
        device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(total_vbuf_bytes)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_buffer err={}", e.as_raw()))?
    };
    let req = unsafe { device.get_buffer_memory_requirements(vbuf) };
    let mem_idx = find_memory_type(
        &mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .ok_or("No HOST_VISIBLE|HOST_COHERENT memory")?;
    let vbuf_mem = unsafe {
        device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
            .map_err(|e| format!("allocate_memory err={}", e.as_raw()))?
    };
    unsafe {
        device
            .bind_buffer_memory(vbuf, vbuf_mem, 0)
            .map_err(|e| format!("bind_buffer_memory err={}", e.as_raw()))?;
    }
    let mapped_ptr = unsafe {
        device
            .map_memory(vbuf_mem, 0, total_vbuf_bytes, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory err={}", e.as_raw()))? as *mut UiQuad
    };
    klog::log(
        KLevel::Info,
        "SDF-UI",
        &format!(
            "Magma Studio 1-Draw-Call Pipeline ready | InstBuf={}KB | PC={}B",
            total_vbuf_bytes / 1024,
            core::mem::size_of::<UiPushConstants>()
        ),
    );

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

    let sem_ci = vk::SemaphoreCreateInfo::default();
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

    let _ = timeline.ensure_video_player(little_core_id);
    let mut video_pass = if ahb_supported {
        Some(VideoVulkanPass::new(&instance, &device, mem_props, render_pass))
    } else {
        None
    };
    let mut in_flight_frames: [Option<Arc<DecodedVideoFrame>>; MAX_FRAMES_IN_FLIGHT] = [None, None];
    let mut last_seen_vgen: u64 = 0;
    let mut video_err_logged = false;

    let start_ticks = read_ticks();
    let mut frame_idx: u64 = 0;
    let mut slot: usize = 0;
    let mut prev_frame_ticks = start_ticks;
    let mut last_gpu_hw_ns: u64 = 0;

    let recreate_sc = |sc: &mut SwapchainBundle| -> bool {
        unsafe {
            let _ = device.device_wait_idle();
        }
        let old_handle = sc.swapchain;
        match build_swapchain_bundle(
            &surface_loader,
            &swapchain_loader,
            &device,
            pdevice,
            surface,
            format,
            render_pass,
            sc.logical_w,
            sc.logical_h,
            old_handle,
            pinned,
        ) {
            Ok(fresh) => {
                let old = core::mem::replace(sc, fresh);
                destroy_swapchain_bundle(&swapchain_loader, &device, old);
                true
            }
            Err(e) => {
                klog::log(KLevel::Warn, "SWAPCHN", &format!("Recreate stopped: {e}"));
                false
            }
        }
    };

    while !stop.load(Ordering::Relaxed) {
        if ve_media::is_export_active() {
            std::thread::sleep(std::time::Duration::from_millis(120));
            prev_frame_ticks = read_ticks();
            continue;
        }
        let active = timeline.is_actively_rendering();
        if !active && !timeline.dirty.swap(false, Ordering::AcqRel) {
            timeline.wait_dirty_timeout(8);
            prev_frame_ticks = read_ticks();
            continue;
        }

        if let Some(ref mut cp) = pacer {
            if cp.wait_next_vsync(&stop).is_none() {
                break;
            }
        }
        if stop.load(Ordering::Relaxed) {
            break;
        }

        let frame_start_ticks = read_ticks();
        let dt_ns = ticks_to_ns(frame_start_ticks.saturating_sub(prev_frame_ticks));
        let dt_sec = (dt_ns as f32 / 1e9).clamp(0.0, 0.15);
        timeline.advance_playback(dt_sec);

        let fence = in_flight_fences[slot];
        let img_avail = img_avail_sems[slot];
        let cmd = cmds[slot];
        let q_base = (slot * 2) as u32;

        unsafe {
            let _ = device.wait_for_fences(&[fence], true, u64::MAX);
        }
        // Release completed slot's AImage safely
        in_flight_frames[slot] = None;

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

        // Check active video frame BEFORE acquire; release AHB VRAM cache ONLY on real media unload/gen-change (NOT black gaps!)
        let active_vframe = timeline.sync_video_and_get_frame();
        let cur_vgen = active_vframe.as_ref().map(|f| f.video_gen).unwrap_or(0);
        let vpu_active = timeline.vpu_stats().active;
        if cur_vgen != last_seen_vgen && (cur_vgen != 0 || !vpu_active) {
            if in_flight_frames.iter().any(|f| f.is_some()) {
                unsafe {
                    let _ = device.wait_for_fences(&in_flight_fences, true, u64::MAX);
                }
                for f in &mut in_flight_frames {
                    *f = None;
                }
            }
            if cur_vgen == 0 && !vpu_active {
                if let Some(vp) = video_pass.as_mut() {
                    vp.release_cache_if_nonempty(&device);
                }
            }
            last_seen_vgen = cur_vgen;
        }

        let t_acq0 = read_ticks();
        let (idx, suboptimal) = match unsafe {
            swapchain_loader.acquire_next_image(sc.swapchain, u64::MAX, img_avail, vk::Fence::null())
        } {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                fps.record_flicker("acquire OUT_OF_DATE_KHR -> recreate");
                if recreate_sc(&mut sc) {
                    continue;
                }
                break;
            }
            Err(e) => {
                fps.record_flicker(&format!("acquire_next_image err={}", e.as_raw()));
                break;
            }
        };
        let t_acq1 = read_ticks();
        if suboptimal {
            fps.record_flicker("acquire SUBOPTIMAL_KHR");
        }

        let render_done = sc.render_done_sems[idx as usize];

        let t_rec0 = read_ticks();
        let quad_slice = unsafe {
            core::slice::from_raw_parts_mut(mapped_ptr.add(slot * MAX_UI_QUADS), MAX_UI_QUADS)
        };
        let quad_count = timeline.build_quads(sc.logical_w as f32, sc.logical_h as f32, quad_slice);

        let time_sec = ticks_to_ns(t_rec0.saturating_sub(start_ticks)) as f32 / 1e9;
        let pc = timeline.push_constants(sc.logical_w as f32, sc.logical_h as f32, time_sec, sc.pre_rot_mode);
        let pc_bytes = unsafe {
            core::slice::from_raw_parts(
                (&pc as *const UiPushConstants) as *const u8,
                core::mem::size_of::<UiPushConstants>(),
            )
        };

        let mut prepared_video = None;
        let mut video_pc_opt: Option<VideoPushConstants> = None;

        if let (Some(vp), Some(vf)) = (video_pass.as_mut(), active_vframe.as_ref()) {
            match vp.prepare_frame(&device, vf) {
                Ok(prep) => {
                    let prect = timeline.preview_rect(sc.logical_w as f32, sc.logical_h as f32);
                    let vrot_mode: u32 = match ((vf.rotation_deg % 360) + 360) % 360 {
                        90 => 1,
                        180 => 2,
                        270 => 3,
                        _ => 0,
                    };
                    let (disp_w, disp_h) = if vrot_mode == 1 || vrot_mode == 3 {
                        (vf.height.max(1) as f32, vf.width.max(1) as f32)
                    } else {
                        (vf.width.max(1) as f32, vf.height.max(1) as f32)
                    };
                    let canvas_ar = prect[2] / prect[3].max(1.0);
                    let video_ar = disp_w / disp_h.max(1.0);
                    let (fit_x, fit_y) = if video_ar > canvas_ar {
                        (1.0, canvas_ar / video_ar)
                    } else {
                        (video_ar / canvas_ar, 1.0)
                    };
                    let u_scale = (vf.width as f32 / vf.ahb_width.max(1) as f32).clamp(0.01, 1.0);
                    let v_scale = (vf.height as f32 / vf.ahb_height.max(1) as f32).clamp(0.01, 1.0);

                    let fx = timeline.fx_snapshot();
                    let auto_uv = vf.is_sw_decoder
                        && (prep.ext_format == 0x268
                            || vf.ahb_format == 0x23
                            || vf.ahb_format == 0x11);
                    let uv_flag = match fx.uv_mode {
                        1 => 1.0,
                        2 => 0.0,
                        _ => if auto_uv { 1.0 } else { 0.0 },
                    };
                    video_pc_opt = Some(VideoPushConstants {
                        rect: prect,
                        viewport: [
                            sc.logical_w as f32,
                            sc.logical_h as f32,
                            sc.pre_rot_mode as f32,
                            vrot_mode as f32,
                        ],
                        uv_crop: [u_scale, v_scale, fit_x, fit_y],
                        fx_color: [fx.exposure, fx.contrast, fx.saturation, fx.vignette],
                        fx_geom: [fx.zoom, fx.tilt_x, 6.0, uv_flag],
                        fx_extra: [fx.sharpness, fx.temp, fx.tilt_y, fx.lut_id as f32],
                        fx_xform: [fx.pan_x, fx.pan_y, fx.rot_rad, 0.0],
                        fx_wheels: fx.packed_wheels(),
                    });
                    prepared_video = Some(prep);
                    in_flight_frames[slot] = Some(Arc::clone(vf));
                }
                Err(e) => {
                    if !video_err_logged {
                        video_err_logged = true;
                        klog::log(KLevel::Err, "VK-VID", &format!("prepare_frame failed: {e}"));
                    }
                }
            }
        }

        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.035, 0.035, 0.042, 1.0],
            },
        }];
        let dyn_vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: sc.extent.width as f32,
            height: sc.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let dyn_sc = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: sc.extent,
        }];

        unsafe {
            let _ = device.reset_fences(&[fence]);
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

            if let Some(ref pv) = prepared_video {
                let (src_qf, dst_qf) = if pv.needs_foreign_acquire && foreign_supported {
                    (vk::QUEUE_FAMILY_FOREIGN_EXT, q_family)
                } else {
                    (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
                };
                let barrier = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(if pv.already_initialized {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    })
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(src_qf)
                    .dst_queue_family_index(dst_qf)
                    .image(pv.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barrier,
                );
            }

            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(sc.fbs[idx as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: sc.extent,
                })
                .clear_values(&clear);
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            device.cmd_set_viewport(cmd, 0, &dyn_vp);
            device.cmd_set_scissor(cmd, 0, &dyn_sc);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, sdf_pipeline);
            device.cmd_push_constants(
                cmd,
                pipe_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                pc_bytes,
            );
            let vbufs = [vbuf];
            let offsets = [(slot as vk::DeviceSize) * slot_bytes];
            device.cmd_bind_vertex_buffers(cmd, 0, &vbufs, &offsets);
            device.cmd_draw(cmd, 6, quad_count, 0, 0);

            if let (Some(pv), Some(vpc)) = (prepared_video.as_ref(), video_pc_opt.as_ref()) {
                let vpc_bytes = core::slice::from_raw_parts(
                    (vpc as *const VideoPushConstants) as *const u8,
                    core::mem::size_of::<VideoPushConstants>(),
                );
                let sets = [pv.desc_set];
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pv.pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pv.pipeline_layout,
                    0,
                    &sets,
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    pv.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    vpc_bytes,
                );
                device.cmd_draw(cmd, 6, 1, 0, 0);
            }

            device.cmd_end_render_pass(cmd);

            if let Some(qp) = ts_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, q_base + 1);
            }
            let _ = device.end_command_buffer(cmd);

            // Wait at TOP_OF_PIPE so GPU-HW timestamp measures PURE silicon execution (not swapchain wait!)
            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];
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
        let swapchains = [sc.swapchain];
        let indices = [idx];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_present)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let mut need_recreate = suboptimal;
        match unsafe { swapchain_loader.queue_present(queue, &present) } {
            Ok(sub) if sub => {
                fps.record_flicker("queue_present SUBOPTIMAL_KHR -> recreate");
                need_recreate = true;
            }
            Ok(_) => {}
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                fps.record_flicker("queue_present OUT_OF_DATE_KHR -> recreate");
                need_recreate = true;
            }
            Err(e) => {
                fps.record_flicker(&format!("queue_present err={}", e.as_raw()));
                break;
            }
        }
        let t_pres1 = read_ticks();

        if need_recreate && !recreate_sc(&mut sc) {
            break;
        }

        if let Some(ref hint) = adpf {
            let active_work_ns = ticks_to_ns(t_pres1.saturating_sub(t_acq1)).max(100_000);
            hint.report_work_ns(active_work_ns as i64);
        }

        let total_ns = ticks_to_ns(frame_start_ticks.saturating_sub(prev_frame_ticks));
        prev_frame_ticks = frame_start_ticks;

        if frame_idx % 12 == 0 {
            let vs = timeline.vpu_stats();
            let (hit_pct, slots) = video_pass
                .as_ref()
                .map(|vp| vp.cache_metrics())
                .unwrap_or((0.0, 0));
            fps.update_video_telemetry(VideoTelemetry {
                active: vs.active,
                is_sw: vs.is_sw_decoder,
                is_proxy: vs.is_proxy,
                proxy_pct: vs.proxy_pct,
                video_fps: vs.video_fps,
                decode_ms: vs.last_decode_ms,
                width: vs.width,
                height: vs.height,
                dropped_frames: vs.dropped_frames,
                ahb_hit_pct: hit_pct,
                ahb_slots: slots,
            });
        }

        if frame_idx > 0 && active {
            fps.push_frame(FrameSample {
                total_ns,
                cpu_rec_ns: ticks_to_ns(t_rec1.saturating_sub(t_rec0)),
                acq_wait_ns: ticks_to_ns(t_acq1.saturating_sub(t_acq0)),
                gpu_hw_ns: last_gpu_hw_ns,
                pres_ns: ticks_to_ns(t_pres1.saturating_sub(t_pres0)),
            });
        }

        frame_idx += 1;
        slot = (slot + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    klog::log(KLevel::Info, "VULKAN", &format!("Studio loop stopped cleanly after {frame_idx} frames"));

    unsafe {
        let _ = device.device_wait_idle();
        drop(in_flight_frames);
        if let Some(mut vp) = video_pass.take() {
            vp.destroy(&device);
        }
        if let Some(qp) = ts_pool {
            device.destroy_query_pool(qp, None);
        }
        for f in in_flight_fences {
            device.destroy_fence(f, None);
        }
        for s in img_avail_sems {
            device.destroy_semaphore(s, None);
        }
        device.destroy_command_pool(cmd_pool, None);
        device.unmap_memory(vbuf_mem);
        device.destroy_buffer(vbuf, None);
        device.free_memory(vbuf_mem, None);
        device.destroy_pipeline(sdf_pipeline, None);
        device.destroy_pipeline_layout(pipe_layout, None);
        destroy_swapchain_bundle(&swapchain_loader, &device, sc);
        device.destroy_render_pass(render_pass, None);
        device.destroy_device(None);
        surface_loader.destroy_surface(surface, None);
        instance.destroy_instance(None);
    }

    Ok(())
}
