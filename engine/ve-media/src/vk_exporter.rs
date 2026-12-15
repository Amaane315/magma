use crate::decoder::DecodedVideoFrame;
use crate::exporter::ExportFxParams;
use crate::vfi_vk::VfiVulkanNet;
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const EXP_VERT_SPV: &[u8] = include_bytes!("../shaders/export_grade_vert.spv");
const EXP_FRAG_SPV: &[u8] = include_bytes!("../shaders/export_grade_frag.spv");
const VFI_IN_RGB_SPV: &[u8] = include_bytes!("../shaders/vfi_in_rgb_frag.spv");
const NV12_UV_SPV: &[u8] = include_bytes!("../shaders/rgb_to_nv12_uv_frag.spv");

const MAX_AHB_CACHE: usize = 16;
const SLOTS: usize = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct ExportPushConstants {
    uv_crop: [f32; 4],
    fx_color: [f32; 4],
    fx_geom: [f32; 4],
    fx_extra: [f32; 4],
    fx_xform: [f32; 4],
    fx_wheels: [u32; 4],
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pick_mem_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    req: vk::MemoryPropertyFlags,
    pref: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..props.memory_type_count {
        if (bits & (1 << i)) != 0
            && props.memory_types[i as usize].property_flags.contains(req | pref)
        {
            return Some(i);
        }
    }
    for i in 0..props.memory_type_count {
        if (bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(req) {
            return Some(i);
        }
    }
    if bits != 0 { Some(bits.trailing_zeros()) } else { None }
}

struct OffscreenTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    fb: vk::Framebuffer,
    extent: vk::Extent2D,
}

struct CachedAhb {
    key: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    initialized: bool,
    last_pts_us: i64,
    last_frame: u64,
}

pub struct VulkanExportRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    q_family: u32,
    foreign_supported: bool,
    ahb_loader: ash::android::external_memory_android_hardware_buffer::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,

    dst_w: u32,
    dst_h: u32,

    cmd_pool: vk::CommandPool,
    cmds: [vk::CommandBuffer; SLOTS],
    fences: [vk::Fence; SLOTS],
    slot_busy: [bool; SLOTS],
    slot_frames: [[Option<Arc<DecodedVideoFrame>>; 2]; SLOTS],

    lin_sampler: vk::Sampler,
    rp_rgba8: vk::RenderPass,
    rp_grade_mrt: vk::RenderPass,
    rp_rg8_xfer: vk::RenderPass,

    vfi: VfiVulkanNet,

    graded_rgb: OffscreenTarget,
    nv12_y: OffscreenTarget,
    fb_grade_mrt: vk::Framebuffer,
    nv12_uv: OffscreenTarget,

    dsl_1tex: vk::DescriptorSetLayout,
    pl_nv12_uv: vk::PipelineLayout,
    pipe_nv12_uv: vk::Pipeline,
    fixed_dp: vk::DescriptorPool,
    ds_nv12_uv: vk::DescriptorSet,

    staging_bufs: [vk::Buffer; SLOTS],
    staging_mems: [vk::DeviceMemory; SLOTS],
    staging_ptrs: [*mut u8; SLOTS],
    staging_size: usize,
    staging_coherent: bool,

    cur_format: vk::Format,
    cur_ext_format: u64,
    use_ycbcr: bool,
    ycbcr_conv: vk::SamplerYcbcrConversion,
    ycbcr_sampler: vk::Sampler,
    dsl_ahb_in: vk::DescriptorSetLayout,
    pl_ahb_in: vk::PipelineLayout,
    pipe_ahb_in: vk::Pipeline,
    dsl_grade: vk::DescriptorSetLayout,
    pl_grade: vk::PipelineLayout,
    pipe_grade: vk::Pipeline,
    ahb_dp: vk::DescriptorPool,
    ds_in_prev: [vk::DescriptorSet; SLOTS],
    ds_in_curr: [vk::DescriptorSet; SLOTS],
    ds_grade: [vk::DescriptorSet; SLOTS],

    cache: Vec<CachedAhb>,
    frame_seq: u64,
    last_vfi_pair: ((u64, i64), (u64, i64)),
    vfi_targets_initialized: bool,
}

unsafe impl Send for VulkanExportRenderer {}

fn create_rp(
    device: &ash::Device,
    fmt: vk::Format,
    final_layout: vk::ImageLayout,
) -> Result<vk::RenderPass, String> {
    let att = [vk::AttachmentDescription::default()
        .format(fmt)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::DONT_CARE)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(final_layout)];
    let cref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&cref)];
    let deps = [vk::SubpassDependency::default()
        .src_subpass(0)
        .dst_subpass(vk::SUBPASS_EXTERNAL)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags::FRAGMENT_SHADER
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
        )
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
    unsafe {
        device
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&att)
                    .subpasses(&sub)
                    .dependencies(&deps),
                None,
            )
            .map_err(|e| format!("create_rp err={}", e.as_raw()))
    }
}

fn create_rp_grade_mrt(device: &ash::Device) -> Result<vk::RenderPass, String> {
    let atts = [
        vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::R8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
    ];
    let crefs = [
        vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
    ];
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&crefs)];
    let deps = [vk::SubpassDependency::default()
        .src_subpass(0)
        .dst_subpass(vk::SUBPASS_EXTERNAL)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
    unsafe {
        device
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&atts)
                    .subpasses(&sub)
                    .dependencies(&deps),
                None,
            )
            .map_err(|e| format!("create_rp_mrt err={}", e.as_raw()))
    }
}

fn create_target(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    w: u32,
    h: u32,
    fmt: vk::Format,
    usage: vk::ImageUsageFlags,
    rp: Option<vk::RenderPass>,
) -> Result<OffscreenTarget, String> {
    let image = unsafe {
        device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(fmt)
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("target img err={}", e.as_raw()))?
    };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mt = pick_mem_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::empty(),
    )
    .ok_or_else(|| "no DEVICE_LOCAL mem".to_string())?;
    let memory = unsafe {
        device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
            .map_err(|e| format!("target alloc err={}", e.as_raw()))?
    };
    unsafe {
        device
            .bind_image_memory(image, memory, 0)
            .map_err(|e| format!("target bind err={}", e.as_raw()))?;
    }
    let view = unsafe {
        device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(fmt)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("target view err={}", e.as_raw()))?
    };
    let fb = if let Some(pass) = rp {
        let atts = [view];
        unsafe {
            device
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&atts)
                        .width(w)
                        .height(h)
                        .layers(1),
                    None,
                )
                .map_err(|e| format!("target fb err={}", e.as_raw()))?
        }
    } else {
        vk::Framebuffer::null()
    };
    Ok(OffscreenTarget {
        image,
        memory,
        view,
        fb,
        extent: vk::Extent2D { width: w, height: h },
    })
}

fn create_quad_pipeline(
    device: &ash::Device,
    vert_spv: &[u8],
    frag_spv: &[u8],
    layout: vk::PipelineLayout,
    rp: vk::RenderPass,
    extent: vk::Extent2D,
    att_count: usize,
) -> Result<vk::Pipeline, String> {
    let vw = spv_words(vert_spv);
    let fw = spv_words(frag_spv);
    let vm = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vw), None)
            .map_err(|e| format!("vm err={}", e.as_raw()))?
    };
    let fm = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fw), None)
            .map_err(|e| format!("fm err={}", e.as_raw()))?
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vm)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fm)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vps = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scs = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    }];
    let vp_st = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&vps)
        .scissors(&scs);
    let rast = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_atts = vec![
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        att_count
    ];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp_st)
        .rasterization_state(&rast)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .layout(layout)
        .render_pass(rp)
        .subpass(0)];
    let res = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) };
    unsafe {
        device.destroy_shader_module(vm, None);
        device.destroy_shader_module(fm, None);
    }
    res.map(|v| v[0]).map_err(|(_, e)| format!("pipe err={}", e.as_raw()))
}

impl VulkanExportRenderer {
    pub fn new_headless(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load().map_err(|e| format!("vk Entry: {e}"))? };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"MagmaExportHeadless")
            .engine_name(c"Tensomic-Magma")
            .api_version(vk::API_VERSION_1_1);
        let instance = unsafe {
            entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)
                .map_err(|e| format!("vk inst err={}", e.as_raw()))?
        };
        let pdevices = unsafe {
            instance
                .enumerate_physical_devices()
                .map_err(|e| format!("pdevs err={}", e.as_raw()))?
        };
        let Some(&pdevice) = pdevices.first() else {
            unsafe { instance.destroy_instance(None) };
            return Err("No Vulkan GPU".to_string());
        };
        let props = unsafe { instance.get_physical_device_properties(pdevice) };
        if dst_w > props.limits.max_image_dimension2_d || dst_h > props.limits.max_image_dimension2_d {
            unsafe { instance.destroy_instance(None) };
            return Err(format!("Target {}x{} exceeds GPU maxImageDimension2D", dst_w, dst_h));
        }

        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(pdevice).unwrap_or_default() };
        let has_ext = |t: &str| {
            avail_exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy() == t)
        };
        if !has_ext("VK_ANDROID_external_memory_android_hardware_buffer") {
            unsafe { instance.destroy_instance(None) };
            return Err("AHB ext unavailable".to_string());
        }
        let foreign_supported = has_ext("VK_EXT_queue_family_foreign");

        let q_props = unsafe { instance.get_physical_device_queue_family_properties(pdevice) };
        let q_family = q_props
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| {
                unsafe { instance.destroy_instance(None) };
                "No graphics+compute queue".to_string()
            })?;

        let mut dev_exts = vec![ash::android::external_memory_android_hardware_buffer::NAME.as_ptr()];
        if foreign_supported {
            dev_exts.push(c"VK_EXT_queue_family_foreign".as_ptr());
        }
        let mut ycbcr_feat = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
            .sampler_ycbcr_conversion(true);
        let priorities = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(q_family)
            .queue_priorities(&priorities)];
        let device = unsafe {
            instance
                .create_device(
                    pdevice,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&q_ci)
                        .enabled_extension_names(&dev_exts)
                        .push_next(&mut ycbcr_feat),
                    None,
                )
                .map_err(|e| {
                    instance.destroy_instance(None);
                    format!("dev err={}", e.as_raw())
                })?
        };
        let queue = unsafe { device.get_device_queue(q_family, 0) };
        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(&instance, &device);

        let cmd_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(q_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("cmd_pool err={}", e.as_raw()))?
        };
        let cmd_vec = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(SLOTS as u32),
                )
                .map_err(|e| format!("cmds err={}", e.as_raw()))?
        };
        let cmds = [cmd_vec[0], cmd_vec[1]];
        let fences = [
            unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("f0 err={}", e.as_raw()))? },
            unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("f1 err={}", e.as_raw()))? },
        ];

        let lin_sampler = unsafe {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .map_err(|e| format!("lin_sampler err={}", e.as_raw()))?
        };

        let rp_rgba8 = create_rp(&device, vk::Format::R8G8B8A8_UNORM, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let rp_grade_mrt = create_rp_grade_mrt(&device)?;
        let rp_rg8_xfer = create_rp(&device, vk::Format::R8G8_UNORM, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;

        let vfi = VfiVulkanNet::new(&device, &mem_props, lin_sampler, rp_rgba8, src_w, src_h)?;

        let cs = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let cx = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;

        let graded_rgb = create_target(&device, &mem_props, dst_w, dst_h, vk::Format::R8G8B8A8_UNORM, cs, None)?;
        let nv12_y = create_target(&device, &mem_props, dst_w, dst_h, vk::Format::R8_UNORM, cx, None)?;
        let mrt_atts = [graded_rgb.view, nv12_y.view];
        let fb_grade_mrt = unsafe {
            device
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(rp_grade_mrt)
                        .attachments(&mrt_atts)
                        .width(dst_w)
                        .height(dst_h)
                        .layers(1),
                    None,
                )
                .map_err(|e| format!("fb_mrt err={}", e.as_raw()))?
        };
        let nv12_uv = create_target(&device, &mem_props, dst_w / 2, dst_h / 2, vk::Format::R8G8_UNORM, cx, Some(rp_rg8_xfer))?;

        let imm = [lin_sampler];
        let b1 = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&imm)];
        let dsl_1tex = unsafe {
            device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b1), None)
                .map_err(|e| format!("dsl1 err={}", e.as_raw()))?
        };
        let pl_nv12_uv = unsafe {
            device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl_1tex]), None)
                .map_err(|e| format!("pl_uv err={}", e.as_raw()))?
        };
        let pipe_nv12_uv = create_quad_pipeline(&device, EXP_VERT_SPV, NV12_UV_SPV, pl_nv12_uv, rp_rg8_xfer, nv12_uv.extent, 1)?;

        let fixed_ps = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 4,
        }];
        let fixed_dp = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&fixed_ps),
                    None,
                )
                .map_err(|e| format!("fixed_dp err={}", e.as_raw()))?
        };
        let ds_nv12_uv = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(fixed_dp)
                        .set_layouts(&[dsl_1tex]),
                )
                .map_err(|e| format!("uv_set err={}", e.as_raw()))?[0]
        };
        let di_rgb = [vk::DescriptorImageInfo::default()
            .image_view(graded_rgb.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(ds_nv12_uv)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&di_rgb)],
                &[],
            );
        }

        let staging_size = ((dst_w as usize) * (dst_h as usize) * 3) / 2;
        let mut staging_bufs = [vk::Buffer::null(); SLOTS];
        let mut staging_mems = [vk::DeviceMemory::null(); SLOTS];
        let mut staging_ptrs = [core::ptr::null_mut(); SLOTS];
        let mut staging_coherent = true;
        for s in 0..SLOTS {
            let buf = unsafe {
                device
                    .create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(staging_size as u64)
                            .usage(vk::BufferUsageFlags::TRANSFER_DST)
                            .sharing_mode(vk::SharingMode::EXCLUSIVE),
                        None,
                    )
                    .map_err(|e| format!("staging_buf err={}", e.as_raw()))?
            };
            let s_req = unsafe { device.get_buffer_memory_requirements(buf) };
            let s_mt = pick_mem_type(
                &mem_props,
                s_req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::HOST_CACHED | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or_else(|| "no HOST_VISIBLE staging mem".to_string())?;
            staging_coherent = mem_props.memory_types[s_mt as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let mem = unsafe {
                device
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(s_req.size)
                            .memory_type_index(s_mt),
                        None,
                    )
                    .map_err(|e| format!("staging_mem err={}", e.as_raw()))?
            };
            unsafe {
                device
                    .bind_buffer_memory(buf, mem, 0)
                    .map_err(|e| format!("bind staging err={}", e.as_raw()))?;
            }
            let ptr = unsafe {
                device
                    .map_memory(mem, 0, staging_size as u64, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("map staging err={}", e.as_raw()))? as *mut u8
            };
            staging_bufs[s] = buf;
            staging_mems[s] = mem;
            staging_ptrs[s] = ptr;
        }

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            q_family,
            foreign_supported,
            ahb_loader,
            mem_props,
            dst_w,
            dst_h,
            cmd_pool,
            cmds,
            fences,
            slot_busy: [false; SLOTS],
            slot_frames: [[None, None], [None, None]],
            lin_sampler,
            rp_rgba8,
            rp_grade_mrt,
            rp_rg8_xfer,
            vfi,
            graded_rgb,
            nv12_y,
            fb_grade_mrt,
            nv12_uv,
            dsl_1tex,
            pl_nv12_uv,
            pipe_nv12_uv,
            fixed_dp,
            ds_nv12_uv,
            staging_bufs,
            staging_mems,
            staging_ptrs,
            staging_size,
            staging_coherent,
            cur_format: vk::Format::UNDEFINED,
            cur_ext_format: 0,
            use_ycbcr: false,
            ycbcr_conv: vk::SamplerYcbcrConversion::null(),
            ycbcr_sampler: vk::Sampler::null(),
            dsl_ahb_in: vk::DescriptorSetLayout::null(),
            pl_ahb_in: vk::PipelineLayout::null(),
            pipe_ahb_in: vk::Pipeline::null(),
            dsl_grade: vk::DescriptorSetLayout::null(),
            pl_grade: vk::PipelineLayout::null(),
            pipe_grade: vk::Pipeline::null(),
            ahb_dp: vk::DescriptorPool::null(),
            ds_in_prev: [vk::DescriptorSet::null(); SLOTS],
            ds_in_curr: [vk::DescriptorSet::null(); SLOTS],
            ds_grade: [vk::DescriptorSet::null(); SLOTS],
            cache: Vec::with_capacity(MAX_AHB_CACHE),
            frame_seq: 0,
            last_vfi_pair: ((0, i64::MIN), (0, i64::MIN)),
            vfi_targets_initialized: false,
        })
    }

    fn clear_cache(&mut self) {
        unsafe {
            for e in self.cache.drain(..) {
                self.device.destroy_image_view(e.view, None);
                self.device.destroy_image(e.image, None);
                self.device.free_memory(e.memory, None);
            }
        }
    }

    fn destroy_ahb_bundle(&mut self) {
        self.clear_cache();
        unsafe {
            if self.ahb_dp != vk::DescriptorPool::null() {
                self.device.destroy_descriptor_pool(self.ahb_dp, None);
                self.ahb_dp = vk::DescriptorPool::null();
            }
            if self.pipe_grade != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipe_grade, None);
                self.pipe_grade = vk::Pipeline::null();
            }
            if self.pl_grade != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.pl_grade, None);
                self.pl_grade = vk::PipelineLayout::null();
            }
            if self.dsl_grade != vk::DescriptorSetLayout::null() {
                self.device.destroy_descriptor_set_layout(self.dsl_grade, None);
                self.dsl_grade = vk::DescriptorSetLayout::null();
            }
            if self.pipe_ahb_in != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipe_ahb_in, None);
                self.pipe_ahb_in = vk::Pipeline::null();
            }
            if self.pl_ahb_in != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.pl_ahb_in, None);
                self.pl_ahb_in = vk::PipelineLayout::null();
            }
            if self.dsl_ahb_in != vk::DescriptorSetLayout::null() {
                self.device.destroy_descriptor_set_layout(self.dsl_ahb_in, None);
                self.dsl_ahb_in = vk::DescriptorSetLayout::null();
            }
            if self.ycbcr_sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.ycbcr_sampler, None);
                self.ycbcr_sampler = vk::Sampler::null();
            }
            if self.ycbcr_conv != vk::SamplerYcbcrConversion::null() {
                self.device.destroy_sampler_ycbcr_conversion(self.ycbcr_conv, None);
                self.ycbcr_conv = vk::SamplerYcbcrConversion::null();
            }
        }
    }

    fn rebuild_ahb_pipelines(
        &mut self,
        fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    ) -> Result<(), String> {
        unsafe { let _ = self.device.device_wait_idle(); }
        self.destroy_ahb_bundle();

        let use_ext = fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let need_ycbcr = use_ext || fmt_props.suggested_ycbcr_model != vk::SamplerYcbcrModelConversion::RGB_IDENTITY;
        let lin_ok = if need_ycbcr {
            fmt_props.format_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER)
        } else {
            fmt_props.format_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        };
        let filter = if lin_ok { vk::Filter::LINEAR } else { vk::Filter::NEAREST };

        let ycbcr_conv = if need_ycbcr {
            let mut ext_fmt = vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
            let mut ci = vk::SamplerYcbcrConversionCreateInfo::default()
                .format(fmt_props.format)
                .ycbcr_model(fmt_props.suggested_ycbcr_model)
                .ycbcr_range(fmt_props.suggested_ycbcr_range)
                .components(fmt_props.sampler_ycbcr_conversion_components)
                .x_chroma_offset(fmt_props.suggested_x_chroma_offset)
                .y_chroma_offset(fmt_props.suggested_y_chroma_offset)
                .chroma_filter(filter)
                .force_explicit_reconstruction(false);
            if use_ext { ci = ci.push_next(&mut ext_fmt); }
            unsafe {
                self.device
                    .create_sampler_ycbcr_conversion(&ci, None)
                    .map_err(|e| format!("ycbcr err={}", e.as_raw()))?
            }
        } else {
            vk::SamplerYcbcrConversion::null()
        };

        let mut samp_ycbcr = vk::SamplerYcbcrConversionInfo::default().conversion(ycbcr_conv);
        let mut samp_ci = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        if need_ycbcr { samp_ci = samp_ci.push_next(&mut samp_ycbcr); }
        let ycbcr_sampler = unsafe {
            self.device
                .create_sampler(&samp_ci, None)
                .map_err(|e| format!("ycbcr samp err={}", e.as_raw()))?
        };

        let imm_y = [ycbcr_sampler];
        let imm_l = [self.lin_sampler];

        let bl = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&imm_y)];
        let dsl_ahb_in = unsafe {
            self.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bl), None)
                .map_err(|e| format!("dsl_in err={}", e.as_raw()))?
        };
        let pc32 = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::FRAGMENT, offset: 0, size: 32 }];
        let pl_ahb_in = unsafe {
            self.device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl_ahb_in])
                        .push_constant_ranges(&pc32),
                    None,
                )
                .map_err(|e| format!("pl_in err={}", e.as_raw()))?
        };
        let pipe_ahb_in = create_quad_pipeline(&self.device, EXP_VERT_SPV, VFI_IN_RGB_SPV, pl_ahb_in, self.rp_rgba8, self.vfi.rgb[0].extent, 1)?;

        let bg = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&imm_y),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&imm_y),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&imm_l),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&imm_l),
        ];
        let dsl_grade = unsafe {
            self.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bg), None)
                .map_err(|e| format!("dsl_grade err={}", e.as_raw()))?
        };
        let pc_grade = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: core::mem::size_of::<ExportPushConstants>() as u32,
        }];
        let pl_grade = unsafe {
            self.device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl_grade])
                        .push_constant_ranges(&pc_grade),
                    None,
                )
                .map_err(|e| format!("pl_grade err={}", e.as_raw()))?
        };
        let pipe_grade = create_quad_pipeline(&self.device, EXP_VERT_SPV, EXP_FRAG_SPV, pl_grade, self.rp_grade_mrt, self.graded_rgb.extent, 2)?;

        let ps = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 24,
        }];
        let ahb_dp = unsafe {
            self.device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(10).pool_sizes(&ps),
                    None,
                )
                .map_err(|e| format!("ahb_dp err={}", e.as_raw()))?
        };
        let sets = unsafe {
            self.device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(ahb_dp)
                        .set_layouts(&[
                            dsl_ahb_in, dsl_ahb_in,
                            dsl_ahb_in, dsl_ahb_in,
                            dsl_grade, dsl_grade,
                        ]),
                )
                .map_err(|e| format!("ahb_sets err={}", e.as_raw()))?
        };

        self.ycbcr_conv = ycbcr_conv;
        self.ycbcr_sampler = ycbcr_sampler;
        self.dsl_ahb_in = dsl_ahb_in;
        self.pl_ahb_in = pl_ahb_in;
        self.pipe_ahb_in = pipe_ahb_in;
        self.dsl_grade = dsl_grade;
        self.pl_grade = pl_grade;
        self.pipe_grade = pipe_grade;
        self.ahb_dp = ahb_dp;
        self.ds_in_prev = [sets[0], sets[1]];
        self.ds_in_curr = [sets[2], sets[3]];
        self.ds_grade = [sets[4], sets[5]];
        self.cur_format = fmt_props.format;
        self.cur_ext_format = fmt_props.external_format;
        self.use_ycbcr = need_ycbcr;

        klog::log(
            KLevel::Info,
            "EXPORT-VK",
            &format!(
                "M14.4 MagmaFlow-Nano v1 HQ-256 VFI + MicroLock + MRT Grade/Y + 2-Slot Async ({}x{}, NN={}x{} | ext=0x{:x} coh={})",
                self.dst_w, self.dst_h, self.vfi.w0, self.vfi.h0, fmt_props.external_format, self.staging_coherent
            ),
        );
        Ok(())
    }

    fn prepare_ahb(&mut self, frame: &DecodedVideoFrame) -> Result<(vk::Image, vk::ImageView, bool, bool), String> {
        let key = frame.ahb_key();
        if let Some(e) = self.cache.iter_mut().find(|x| x.key == key) {
            e.last_frame = self.frame_seq;
            let was = e.initialized;
            let changed = !was || e.last_pts_us != frame.pts_us;
            e.initialized = true;
            e.last_pts_us = frame.pts_us;
            return Ok((e.image, e.view, was, changed));
        }

        let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let (alloc_size, mem_bits) = {
            let mut props = vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
            unsafe {
                self.ahb_loader
                    .get_android_hardware_buffer_properties(frame.ahb_ptr() as *const vk::AHardwareBuffer, &mut props)
                    .map_err(|e| format!("ahb_props err={}", e.as_raw()))?;
            }
            (props.allocation_size, props.memory_type_bits)
        };

        if self.pipe_grade == vk::Pipeline::null()
            || self.cur_format != fmt_props.format
            || self.cur_ext_format != fmt_props.external_format
        {
            self.rebuild_ahb_pipelines(&fmt_props)?;
        }

        if self.cache.len() >= MAX_AHB_CACHE {
            let oldest = self
                .cache
                .iter()
                .enumerate()
                .filter(|(_, e)| e.last_frame.saturating_add(4) <= self.frame_seq)
                .min_by_key(|(_, e)| e.last_frame)
                .map(|(i, _)| i);
            if let Some(idx) = oldest {
                let old = self.cache.swap_remove(idx);
                unsafe {
                    self.device.destroy_image_view(old.view, None);
                    self.device.destroy_image(old.image, None);
                    self.device.free_memory(old.memory, None);
                }
            } else {
                unsafe { let _ = self.device.device_wait_idle(); }
                self.clear_cache();
            }
        }

        let use_ext = fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let mut ext_mem = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let mut ext_fmt = vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
        let mut img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt_props.format)
            .extent(vk::Extent3D {
                width: frame.ahb_width.max(1),
                height: frame.ahb_height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_mem);
        if use_ext { img_ci = img_ci.push_next(&mut ext_fmt); }

        let image = unsafe {
            self.device
                .create_image(&img_ci, None)
                .map_err(|e| format!("ahb img err={}", e.as_raw()))?
        };
        let mt = pick_mem_type(&self.mem_props, mem_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| "no AHB mem".to_string())?;
        let mut imp = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(frame.ahb_ptr() as *mut vk::AHardwareBuffer);
        let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let memory = unsafe {
            self.device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(alloc_size)
                        .memory_type_index(mt)
                        .push_next(&mut imp)
                        .push_next(&mut ded),
                    None,
                )
                .map_err(|e| format!("ahb alloc err={}", e.as_raw()))?
        };
        unsafe {
            self.device
                .bind_image_memory(image, memory, 0)
                .map_err(|e| format!("ahb bind err={}", e.as_raw()))?;
        }
        let mut vy = vk::SamplerYcbcrConversionInfo::default().conversion(self.ycbcr_conv);
        let mut v_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(fmt_props.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        if self.use_ycbcr { v_ci = v_ci.push_next(&mut vy); }
        let view = unsafe {
            self.device
                .create_image_view(&v_ci, None)
                .map_err(|e| format!("ahb view err={}", e.as_raw()))?
        };

        self.cache.push(CachedAhb {
            key,
            image,
            memory,
            view,
            initialized: true,
            last_pts_us: frame.pts_us,
            last_frame: self.frame_seq,
        });
        Ok((image, view, false, true))
    }

    pub fn submit_render(
        &mut self,
        slot: usize,
        prev_frame: &Arc<DecodedVideoFrame>,
        curr_frame: &Arc<DecodedVideoFrame>,
        blend_t: f32,
        fx: &ExportFxParams,
    ) -> Result<(), String> {
        if self.slot_busy[slot] {
            unsafe { let _ = self.device.wait_for_fences(&[self.fences[slot]], true, u64::MAX); }
            self.slot_busy[slot] = false;
            self.slot_frames[slot] = [None, None];
        }

        self.frame_seq = self.frame_seq.wrapping_add(1);

        let (prev_img, prev_view, prev_init, prev_changed) = self.prepare_ahb(prev_frame)?;
        let (curr_img, curr_view, curr_init, curr_changed) = self.prepare_ahb(curr_frame)?;

        let prev_key = (prev_frame.ahb_key(), prev_frame.pts_us);
        let curr_key = (curr_frame.ahb_key(), curr_frame.pts_us);
        let need_vfi = blend_t > 0.03 && blend_t < 0.97 && prev_key != curr_key;
        let pair_key = (prev_key, curr_key);
        let recompute_vfi = need_vfi && pair_key != self.last_vfi_pair;

        let (prev_bank, curr_bank) = if self.vfi.bank_key[0] == prev_key {
            (0usize, 1usize)
        } else if self.vfi.bank_key[1] == prev_key {
            (1usize, 0usize)
        } else {
            (0usize, 1usize)
        };
        let build_prev = recompute_vfi && self.vfi.bank_key[prev_bank] != prev_key;
        let build_curr = recompute_vfi && self.vfi.bank_key[curr_bank] != curr_key;

        let di = |v: vk::ImageView| [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let di_p = di(prev_view);
        let di_c = di(curr_view);
        let di_fl = di(self.vfi.out_flow.view);
        let di_rs = di(self.vfi.out_res.view);

        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default().dst_set(self.ds_in_prev[slot]).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_p),
                    vk::WriteDescriptorSet::default().dst_set(self.ds_in_curr[slot]).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_c),
                    vk::WriteDescriptorSet::default().dst_set(self.ds_grade[slot]).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_p),
                    vk::WriteDescriptorSet::default().dst_set(self.ds_grade[slot]).dst_binding(1).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_c),
                    vk::WriteDescriptorSet::default().dst_set(self.ds_grade[slot]).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_fl),
                    vk::WriteDescriptorSet::default().dst_set(self.ds_grade[slot]).dst_binding(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_rs),
                ],
                &[],
            );
        }

        let u_scale = (curr_frame.width as f32 / curr_frame.ahb_width.max(1) as f32).clamp(0.01, 1.0);
        let v_scale = (curr_frame.height as f32 / curr_frame.ahb_height.max(1) as f32).clamp(0.01, 1.0);
        let vrot_mode = match curr_frame.rotation_deg.rem_euclid(360) {
            90 => 1.0,
            180 => 2.0,
            270 => 3.0,
            _ => 0.0,
        };
        let (disp_w, disp_h) = if curr_frame.rotation_deg.rem_euclid(360) == 90 || curr_frame.rotation_deg.rem_euclid(360) == 270 {
            (curr_frame.height as f32, curr_frame.width as f32)
        } else {
            (curr_frame.width as f32, curr_frame.height as f32)
        };
        let src_ar = disp_w / disp_h.max(1.0);
        let dst_ar = self.dst_w as f32 / self.dst_h.max(1) as f32;
        let (fit_x, fit_y) = if src_ar > dst_ar { (1.0, dst_ar / src_ar) } else { (src_ar / dst_ar, 1.0) };

        let auto_uv = curr_frame.is_sw_decoder
            && (self.cur_ext_format == 0x268 || curr_frame.ahb_format == 0x23 || curr_frame.ahb_format == 0x11);
        let uv_flag = match fx.uv_mode { 1 => 1.0, 2 => 0.0, _ => if auto_uv { 1.0 } else { 0.0 } };
        let upscaling = self.dst_w > curr_frame.width || self.dst_h > curr_frame.height;
        let eff_sharp = if upscaling { fx.sharpness.max(0.45) } else { fx.sharpness };

        let in_pc: [f32; 8] = [
            u_scale,
            v_scale,
            0.25 * u_scale / self.vfi.w0 as f32,
            0.25 * v_scale / self.vfi.h0 as f32,
            uv_flag,
            0.0,
            0.0,
            0.0,
        ];
        let eff_bt = if prev_key == curr_key { 1.0 } else { blend_t.clamp(0.0, 1.0) };
        let grade_pc = ExportPushConstants {
            uv_crop: [u_scale, v_scale, fit_x, fit_y],
            fx_color: [fx.exposure, fx.contrast, fx.saturation, fx.vignette],
            fx_geom: [fx.zoom, fx.tilt_x, vrot_mode, uv_flag],
            fx_extra: [eff_sharp, fx.temp, fx.tilt_y, fx.lut_id as f32],
            fx_xform: [fx.pan_x, fx.pan_y, fx.rot_rad, eff_bt],
            fx_wheels: fx.packed_wheels,
        };

        let as_bytes = |ptr: *const u8, len: usize| unsafe { core::slice::from_raw_parts(ptr, len) };
        let cmd = self.cmds[slot];
        let fence = self.fences[slot];

        unsafe {
            let _ = self.device.reset_fences(&[fence]);
            let _ = self.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty());
            let _ = self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            );

            // Serialize shared offscreen/arena writes after previous slot's reads & transfers
            let mem_bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::SHADER_WRITE)];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mem_bar,
                &[],
                &[],
            );

            if !self.vfi_targets_initialized {
                let mk_init = |img: vk::Image| {
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                };
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[mk_init(self.vfi.out_flow.image), mk_init(self.vfi.out_res.image)],
                );
                self.vfi_targets_initialized = true;
            }

            let mk_ahb_bar = |img: vk::Image, init: bool, changed: bool| {
                let (sqf, dqf) = if changed && self.foreign_supported {
                    (vk::QUEUE_FAMILY_FOREIGN_EXT, self.q_family)
                } else {
                    (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
                };
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(if init { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL } else { vk::ImageLayout::UNDEFINED })
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(sqf)
                    .dst_queue_family_index(dqf)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
            };
            if prev_img == curr_img {
                self.device.cmd_pipeline_barrier(
                    cmd, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(), &[], &[], &[mk_ahb_bar(curr_img, curr_init, curr_changed)],
                );
            } else {
                self.device.cmd_pipeline_barrier(
                    cmd, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(), &[], &[], &[mk_ahb_bar(prev_img, prev_init, prev_changed), mk_ahb_bar(curr_img, curr_init, curr_changed)],
                );
            }

            let run_pass = |rp: vk::RenderPass, fb: vk::Framebuffer, ext: vk::Extent2D, pipe: vk::Pipeline, pl: vk::PipelineLayout, ds: vk::DescriptorSet, pc_opt: Option<&[u8]>| {
                self.device.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(rp)
                        .framebuffer(fb)
                        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext }),
                    vk::SubpassContents::INLINE,
                );
                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, pl, 0, &[ds], &[]);
                if let Some(pb) = pc_opt {
                    self.device.cmd_push_constants(cmd, pl, vk::ShaderStageFlags::FRAGMENT, 0, pb);
                }
                self.device.cmd_draw(cmd, 6, 1, 0, 0);
                self.device.cmd_end_render_pass(cmd);
            };

            if recompute_vfi {
                let ipc_b = as_bytes(in_pc.as_ptr() as *const u8, 32);
                if build_prev {
                    run_pass(self.rp_rgba8, self.vfi.rgb[prev_bank].fb, self.vfi.rgb[prev_bank].extent, self.pipe_ahb_in, self.pl_ahb_in, self.ds_in_prev[slot], Some(ipc_b));
                    self.vfi.record_encode(&self.device, cmd, prev_bank);
                    self.vfi.bank_key[prev_bank] = prev_key;
                }
                if build_curr {
                    run_pass(self.rp_rgba8, self.vfi.rgb[curr_bank].fb, self.vfi.rgb[curr_bank].extent, self.pipe_ahb_in, self.pl_ahb_in, self.ds_in_curr[slot], Some(ipc_b));
                    self.vfi.record_encode(&self.device, cmd, curr_bank);
                    self.vfi.bank_key[curr_bank] = curr_key;
                }
                self.vfi.record_decode_and_head(&self.device, cmd, prev_bank, curr_bank);
                self.last_vfi_pair = pair_key;
            }

            let gpc_b = as_bytes((&grade_pc as *const ExportPushConstants) as *const u8, core::mem::size_of::<ExportPushConstants>());
            run_pass(self.rp_grade_mrt, self.fb_grade_mrt, self.graded_rgb.extent, self.pipe_grade, self.pl_grade, self.ds_grade[slot], Some(gpc_b));
            run_pass(self.rp_rg8_xfer, self.nv12_uv.fb, self.nv12_uv.extent, self.pipe_nv12_uv, self.pl_nv12_uv, self.ds_nv12_uv, None);

            let y_bytes = (self.dst_w as u64) * (self.dst_h as u64);
            let sub = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let reg_y = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: sub,
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D { width: self.dst_w, height: self.dst_h, depth: 1 },
            }];
            let reg_uv = [vk::BufferImageCopy {
                buffer_offset: y_bytes,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: sub,
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D { width: self.dst_w / 2, height: self.dst_h / 2, depth: 1 },
            }];
            self.device.cmd_copy_image_to_buffer(cmd, self.nv12_y.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.staging_bufs[slot], &reg_y);
            self.device.cmd_copy_image_to_buffer(cmd, self.nv12_uv.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.staging_bufs[slot], &reg_uv);

            let _ = self.device.end_command_buffer(cmd);
            let cmds = [cmd];
            self.device
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)
                .map_err(|e| format!("exp submit err={}", e.as_raw()))?;
        }

        self.slot_frames[slot] = [Some(Arc::clone(prev_frame)), Some(Arc::clone(curr_frame))];
        self.slot_busy[slot] = true;
        Ok(())
    }

    pub fn collect_to_encoder_buf(
        &mut self,
        slot: usize,
        dst_buf: &mut [u8],
        enc_stride: usize,
        enc_slice_h: usize,
        enc_is_nv12: bool,
    ) -> Result<(), String> {
        if !self.slot_busy[slot] {
            return Ok(());
        }
        let t_wait0 = read_ticks();
        unsafe {
            let _ = self.device.wait_for_fences(&[self.fences[slot]], true, u64::MAX);
            if !self.staging_coherent {
                let _ = self.device.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(self.staging_mems[slot])
                    .offset(0)
                    .size(vk::WHOLE_SIZE)]);
            }
        }
        self.slot_busy[slot] = false;
        self.slot_frames[slot] = [None, None];

        let src = unsafe { core::slice::from_raw_parts(self.staging_ptrs[slot], self.staging_size) };
        let dw = self.dst_w as usize;
        let dh = self.dst_h as usize;
        let src_y_len = dw * dh;
        let dst_y_len = enc_stride * enc_slice_h;
        let ch = dh / 2;

        if enc_is_nv12 && enc_stride == dw && enc_slice_h == dh && dst_buf.len() >= self.staging_size {
            dst_buf[..self.staging_size].copy_from_slice(src);
        } else if enc_is_nv12 && dst_buf.len() >= dst_y_len + enc_stride * ch {
            for y in 0..dh {
                dst_buf[y * enc_stride..y * enc_stride + dw].copy_from_slice(&src[y * dw..(y + 1) * dw]);
            }
            let src_uv = &src[src_y_len..];
            for cy in 0..ch {
                let d_off = dst_y_len + cy * enc_stride;
                dst_buf[d_off..d_off + dw].copy_from_slice(&src_uv[cy * dw..(cy + 1) * dw]);
            }
        } else {
            let c_stride = enc_stride / 2;
            let c_slice = enc_slice_h / 2;
            let u_base = dst_y_len;
            let v_base = dst_y_len + c_stride * c_slice;
            if dst_buf.len() >= v_base + c_stride * ch {
                for y in 0..dh {
                    dst_buf[y * enc_stride..y * enc_stride + dw].copy_from_slice(&src[y * dw..(y + 1) * dw]);
                }
                let src_uv = &src[src_y_len..];
                let cw = dw / 2;
                for cy in 0..ch {
                    let srow = &src_uv[cy * dw..(cy + 1) * dw];
                    let u_off = u_base + cy * c_stride;
                    let v_off = v_base + cy * c_stride;
                    for cx in 0..cw {
                        dst_buf[u_off + cx] = srow[cx * 2];
                        dst_buf[v_off + cx] = srow[cx * 2 + 1];
                    }
                }
            }
        }

        let dt_us = ticks_to_ns(read_ticks().saturating_sub(t_wait0)) / 1_000;
        klog::record_stage_us("EXP_GPU", dt_us);
        Ok(())
    }
}

fn destroy_target(device: &ash::Device, t: &OffscreenTarget) {
    unsafe {
        if t.fb != vk::Framebuffer::null() {
            device.destroy_framebuffer(t.fb, None);
        }
        device.destroy_image_view(t.view, None);
        device.destroy_image(t.image, None);
        device.free_memory(t.memory, None);
    }
}

impl Drop for VulkanExportRenderer {
    fn drop(&mut self) {
        unsafe { let _ = self.device.device_wait_idle(); }
        self.slot_frames = [[None, None], [None, None]];
        self.destroy_ahb_bundle();
        self.vfi.destroy(&self.device);
        unsafe {
            for s in 0..SLOTS {
                self.device.unmap_memory(self.staging_mems[s]);
                self.device.destroy_buffer(self.staging_bufs[s], None);
                self.device.free_memory(self.staging_mems[s], None);
                self.device.destroy_fence(self.fences[s], None);
            }
            self.device.destroy_descriptor_pool(self.fixed_dp, None);
            self.device.destroy_pipeline(self.pipe_nv12_uv, None);
            self.device.destroy_pipeline_layout(self.pl_nv12_uv, None);
            self.device.destroy_descriptor_set_layout(self.dsl_1tex, None);
            self.device.destroy_framebuffer(self.fb_grade_mrt, None);
            destroy_target(&self.device, &self.nv12_uv);
            destroy_target(&self.device, &self.nv12_y);
            destroy_target(&self.device, &self.graded_rgb);
            self.device.destroy_render_pass(self.rp_rg8_xfer, None);
            self.device.destroy_render_pass(self.rp_grade_mrt, None);
            self.device.destroy_render_pass(self.rp_rgba8, None);
            self.device.destroy_sampler(self.lin_sampler, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
