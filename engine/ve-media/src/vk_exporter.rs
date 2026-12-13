use crate::decoder::DecodedVideoFrame;
use crate::exporter::ExportFxParams;
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const EXP_VERT_SPV: &[u8] = include_bytes!("../shaders/export_grade_vert.spv");
const EXP_FRAG_SPV: &[u8] = include_bytes!("../shaders/export_grade_frag.spv");
const MAX_IN_FLIGHT: usize = 2;
const MAX_AHB_CACHE: usize = 16;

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

fn pick_ahb_mem(props: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Option<u32> {
    for i in 0..props.memory_type_count {
        if (bits & (1 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(i);
        }
    }
    if bits != 0 {
        Some(bits.trailing_zeros())
    } else {
        None
    }
}

struct CachedAhb {
    key: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    initialized: bool,
    last_frame: u64,
}

pub struct VulkanExportRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: ash::Device,
    queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    ahb_loader: ash::android::external_memory_android_hardware_buffer::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,

    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    sc_views: Vec<vk::ImageView>,
    sc_fbs: Vec<vk::Framebuffer>,
    render_done_sems: Vec<vk::Semaphore>,

    cmd_pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    img_avail_sems: Vec<vk::Semaphore>,
    fences: Vec<vk::Fence>,
    in_flight_frames: [(Option<Arc<DecodedVideoFrame>>, Option<Arc<DecodedVideoFrame>>); MAX_IN_FLIGHT],
    slot: usize,
    frame_seq: u64,

    cur_format: vk::Format,
    cur_ext_format: u64,
    use_ycbcr: bool,
    ycbcr_conv: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    desc_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    desc_sets: [vk::DescriptorSet; MAX_IN_FLIGHT],
    cache: Vec<CachedAhb>,
}

unsafe impl Send for VulkanExportRenderer {}

impl VulkanExportRenderer {
    pub fn new(encoder_window: *mut c_void, dst_w: u32, dst_h: u32) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load().map_err(|e| format!("vk Entry: {e}"))? };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"MagmaExport")
            .engine_name(c"Tensomic-Magma")
            .api_version(vk::API_VERSION_1_1);
        let inst_exts = [
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::android_surface::NAME.as_ptr(),
        ];
        let instance = unsafe {
            entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app_info)
                        .enabled_extension_names(&inst_exts),
                    None,
                )
                .map_err(|e| format!("exp vk create_instance err={}", e.as_raw()))?
        };
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let android_surface = ash::khr::android_surface::Instance::new(&entry, &instance);
        let surface = match unsafe {
            android_surface.create_android_surface(
                &vk::AndroidSurfaceCreateInfoKHR::default().window(encoder_window),
                None,
            )
        } {
            Ok(s) => s,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(format!("exp surface err={}", e.as_raw()));
            }
        };

        let pdevices = unsafe {
            instance
                .enumerate_physical_devices()
                .map_err(|e| format!("exp pdevs err={}", e.as_raw()))?
        };
        let Some(&pdevice) = pdevices.first() else {
            unsafe {
                surface_loader.destroy_surface(surface, None);
                instance.destroy_instance(None);
            }
            return Err("No Vulkan GPU".to_string());
        };
        let props = unsafe { instance.get_physical_device_properties(pdevice) };
        let max_dim = props.limits.max_image_dimension2_d;
        if dst_w > max_dim || dst_h > max_dim {
            unsafe {
                surface_loader.destroy_surface(surface, None);
                instance.destroy_instance(None);
            }
            return Err(format!(
                "Target {}x{} exceeds GPU maxImageDimension2D ({})",
                dst_w, dst_h, max_dim
            ));
        }

        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };
        let avail_exts = unsafe {
            instance
                .enumerate_device_extension_properties(pdevice)
                .unwrap_or_default()
        };
        let has_ext = |t: &str| {
            avail_exts.iter().any(|e| {
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy() == t
            })
        };
        if !has_ext("VK_ANDROID_external_memory_android_hardware_buffer") {
            unsafe {
                surface_loader.destroy_surface(surface, None);
                instance.destroy_instance(None);
            }
            return Err("AHB ext unavailable".to_string());
        }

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
            .ok_or_else(|| {
                unsafe {
                    surface_loader.destroy_surface(surface, None);
                    instance.destroy_instance(None);
                }
                "No present queue for export encoder surface".to_string()
            })?;

        let mut dev_exts = vec![
            ash::khr::swapchain::NAME.as_ptr(),
            ash::android::external_memory_android_hardware_buffer::NAME.as_ptr(),
        ];
        if has_ext("VK_EXT_queue_family_foreign") {
            dev_exts.push(c"VK_EXT_queue_family_foreign".as_ptr());
        }
        let mut ycbcr_feat = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
            .sampler_ycbcr_conversion(true);
        let priorities = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(q_family)
            .queue_priorities(&priorities)];
        let device = match unsafe {
            instance.create_device(
                pdevice,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&q_ci)
                    .enabled_extension_names(&dev_exts)
                    .push_next(&mut ycbcr_feat),
                None,
            )
        } {
            Ok(d) => d,
            Err(e) => {
                unsafe {
                    surface_loader.destroy_surface(surface, None);
                    instance.destroy_instance(None);
                }
                return Err(format!("exp create_device err={}", e.as_raw()));
            }
        };
        let queue = unsafe { device.get_device_queue(q_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let ahb_loader =
            ash::android::external_memory_android_hardware_buffer::Device::new(&instance, &device);

        let caps = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(pdevice, surface)
                .map_err(|e| format!("exp surface_caps err={}", e.as_raw()))?
        };
        let formats = unsafe {
            surface_loader
                .get_physical_device_surface_formats(pdevice, surface)
                .map_err(|e| format!("exp surface_formats err={}", e.as_raw()))?
        };
        let format = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::R8G8B8A8_UNORM)
            .unwrap_or(formats[0]);

        let extent = vk::Extent2D {
            width: dst_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: dst_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        };
        let mut img_cnt = caps.min_image_count.max(3);
        if caps.max_image_count > 0 && img_cnt > caps.max_image_count {
            img_cnt = caps.max_image_count;
        }
        let alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };

        let swapchain = unsafe {
            swapchain_loader
                .create_swapchain(
                    &vk::SwapchainCreateInfoKHR::default()
                        .surface(surface)
                        .min_image_count(img_cnt)
                        .image_format(format.format)
                        .image_color_space(format.color_space)
                        .image_extent(extent)
                        .image_array_layers(1)
                        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                        .composite_alpha(alpha)
                        .present_mode(vk::PresentModeKHR::FIFO)
                        .clipped(true),
                    None,
                )
                .map_err(|e| format!("exp swapchain err={}", e.as_raw()))?
        };
        let sc_images = unsafe {
            swapchain_loader
                .get_swapchain_images(swapchain)
                .map_err(|e| format!("exp sc_images err={}", e.as_raw()))?
        };

        let att = [vk::AttachmentDescription::default()
            .format(format.format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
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
        let render_pass = unsafe {
            device
                .create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(&att)
                        .subpasses(&subpass),
                    None,
                )
                .map_err(|e| format!("exp rp err={}", e.as_raw()))?
        };

        let sem_ci = vk::SemaphoreCreateInfo::default();
        let mut sc_views = Vec::with_capacity(sc_images.len());
        let mut sc_fbs = Vec::with_capacity(sc_images.len());
        let mut render_done_sems = Vec::with_capacity(sc_images.len());
        for &img in &sc_images {
            let v = unsafe {
                device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format.format)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )
                    .map_err(|e| format!("exp view err={}", e.as_raw()))?
            };
            let fb_att = [v];
            let fb = unsafe {
                device
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(render_pass)
                            .attachments(&fb_att)
                            .width(extent.width)
                            .height(extent.height)
                            .layers(1),
                        None,
                    )
                    .map_err(|e| format!("exp fb err={}", e.as_raw()))?
            };
            sc_views.push(v);
            sc_fbs.push(fb);
            render_done_sems.push(unsafe {
                device
                    .create_semaphore(&sem_ci, None)
                    .map_err(|e| format!("exp sem err={}", e.as_raw()))?
            });
        }

        let cmd_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(q_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("exp cmd_pool err={}", e.as_raw()))?
        };
        let cmds = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(MAX_IN_FLIGHT as u32),
                )
                .map_err(|e| format!("exp cmds err={}", e.as_raw()))?
        };
        let fence_ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let mut img_avail_sems = Vec::with_capacity(MAX_IN_FLIGHT);
        let mut fences = Vec::with_capacity(MAX_IN_FLIGHT);
        for _ in 0..MAX_IN_FLIGHT {
            img_avail_sems.push(unsafe {
                device
                    .create_semaphore(&sem_ci, None)
                    .map_err(|e| format!("exp avail sem err={}", e.as_raw()))?
            });
            fences.push(unsafe {
                device
                    .create_fence(&fence_ci, None)
                    .map_err(|e| format!("exp fence err={}", e.as_raw()))?
            });
        }

        Ok(Self {
            _entry: entry,
            instance,
            surface_loader,
            surface,
            device,
            queue,
            swapchain_loader,
            ahb_loader,
            mem_props,
            swapchain,
            extent,
            render_pass,
            sc_views,
            sc_fbs,
            render_done_sems,
            cmd_pool,
            cmds,
            img_avail_sems,
            fences,
            in_flight_frames: [(None, None), (None, None)],
            slot: 0,
            frame_seq: 0,
            cur_format: vk::Format::UNDEFINED,
            cur_ext_format: 0,
            use_ycbcr: false,
            ycbcr_conv: vk::SamplerYcbcrConversion::null(),
            sampler: vk::Sampler::null(),
            desc_set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            desc_pool: vk::DescriptorPool::null(),
            desc_sets: [vk::DescriptorSet::null(); MAX_IN_FLIGHT],
            cache: Vec::with_capacity(MAX_AHB_CACHE),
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

    fn destroy_bundle(&mut self) {
        self.clear_cache();
        unsafe {
            if self.desc_pool != vk::DescriptorPool::null() {
                self.device.destroy_descriptor_pool(self.desc_pool, None);
                self.desc_pool = vk::DescriptorPool::null();
                self.desc_sets = [vk::DescriptorSet::null(); MAX_IN_FLIGHT];
            }
            if self.pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.pipeline_layout, None);
                self.pipeline_layout = vk::PipelineLayout::null();
            }
            if self.desc_set_layout != vk::DescriptorSetLayout::null() {
                self.device.destroy_descriptor_set_layout(self.desc_set_layout, None);
                self.desc_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.sampler, None);
                self.sampler = vk::Sampler::null();
            }
            if self.ycbcr_conv != vk::SamplerYcbcrConversion::null() {
                self.device.destroy_sampler_ycbcr_conversion(self.ycbcr_conv, None);
                self.ycbcr_conv = vk::SamplerYcbcrConversion::null();
            }
        }
    }

    fn rebuild_pipeline(
        &mut self,
        fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    ) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.destroy_bundle();

        let use_ext = fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let need_ycbcr = use_ext
            || fmt_props.suggested_ycbcr_model != vk::SamplerYcbcrModelConversion::RGB_IDENTITY;
        let lin_ok = if need_ycbcr {
            fmt_props
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER)
        } else {
            fmt_props
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        };
        let filter = if lin_ok { vk::Filter::LINEAR } else { vk::Filter::NEAREST };

        let ycbcr_conv = if need_ycbcr {
            let mut ext_fmt =
                vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
            let mut ci = vk::SamplerYcbcrConversionCreateInfo::default()
                .format(fmt_props.format)
                .ycbcr_model(fmt_props.suggested_ycbcr_model)
                .ycbcr_range(fmt_props.suggested_ycbcr_range)
                .components(fmt_props.sampler_ycbcr_conversion_components)
                .x_chroma_offset(fmt_props.suggested_x_chroma_offset)
                .y_chroma_offset(fmt_props.suggested_y_chroma_offset)
                .chroma_filter(filter)
                .force_explicit_reconstruction(false);
            if use_ext {
                ci = ci.push_next(&mut ext_fmt);
            }
            unsafe {
                self.device
                    .create_sampler_ycbcr_conversion(&ci, None)
                    .map_err(|e| format!("exp ycbcr err={}", e.as_raw()))?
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
        if need_ycbcr {
            samp_ci = samp_ci.push_next(&mut samp_ycbcr);
        }
        let sampler = unsafe {
            self.device
                .create_sampler(&samp_ci, None)
                .map_err(|e| format!("exp sampler err={}", e.as_raw()))?
        };
        let immut = [sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&immut),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&immut),
        ];
        let dsl = unsafe {
            self.device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("exp dsl err={}", e.as_raw()))?
        };
        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: core::mem::size_of::<ExportPushConstants>() as u32,
        }];
        let layouts = [dsl];
        let pl = unsafe {
            self.device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&pc_range),
                    None,
                )
                .map_err(|e| format!("exp pl err={}", e.as_raw()))?
        };

        let vw = spv_words(EXP_VERT_SPV);
        let fw = spv_words(EXP_FRAG_SPV);
        let vm = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vw), None)
                .map_err(|e| format!("exp vm err={}", e.as_raw()))?
        };
        let fm = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fw), None)
                .map_err(|e| format!("exp fm err={}", e.as_raw()))?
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
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scs = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.extent,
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
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let pipe_ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp_st)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .layout(pl)
            .render_pass(self.render_pass)
            .subpass(0)];

        let pipe = unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
                .map_err(|(_, e)| format!("exp pipeline err={}", e.as_raw()))?[0]
        };
        unsafe {
            self.device.destroy_shader_module(vm, None);
            self.device.destroy_shader_module(fm, None);
        }

        let ps = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: (MAX_IN_FLIGHT as u32) * 2 + 2,
        }];
        let dp = unsafe {
            self.device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets((MAX_IN_FLIGHT as u32) + 1)
                        .pool_sizes(&ps),
                    None,
                )
                .map_err(|e| format!("exp dp err={}", e.as_raw()))?
        };
        let dsl_arr = [dsl; MAX_IN_FLIGHT];
        let allocated = unsafe {
            self.device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&dsl_arr),
                )
                .map_err(|e| format!("exp alloc_ds err={}", e.as_raw()))?
        };

        self.ycbcr_conv = ycbcr_conv;
        self.sampler = sampler;
        self.desc_set_layout = dsl;
        self.pipeline_layout = pl;
        self.pipeline = pipe;
        self.desc_pool = dp;
        self.desc_sets = [allocated[0], allocated[1]];
        self.cur_format = fmt_props.format;
        self.cur_ext_format = fmt_props.external_format;
        self.use_ycbcr = need_ycbcr;

        klog::log(
            KLevel::Info,
            "EXPORT-VK",
            &format!(
                "Vulkan Optical-Flow+Grade Pipeline ready ({}x{} | ext=0x{:x} lin={})",
                self.extent.width, self.extent.height, fmt_props.external_format, lin_ok
            ),
        );
        Ok(())
    }

    fn prepare_ahb(&mut self, frame: &DecodedVideoFrame) -> Result<(vk::Image, vk::ImageView, bool), String> {
        let key = frame.ahb_key();
        if let Some(e) = self.cache.iter_mut().find(|x| x.key == key) {
            e.last_frame = self.frame_seq;
            let was_init = e.initialized;
            e.initialized = true;
            return Ok((e.image, e.view, was_init));
        }

        let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let (alloc_size, mem_bits) = {
            let mut props =
                vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
            unsafe {
                self.ahb_loader
                    .get_android_hardware_buffer_properties(
                        frame.ahb_ptr() as *const vk::AHardwareBuffer,
                        &mut props,
                    )
                    .map_err(|e| format!("exp ahb_props err={}", e.as_raw()))?;
            }
            (props.allocation_size, props.memory_type_bits)
        };

        if self.pipeline == vk::Pipeline::null()
            || self.cur_format != fmt_props.format
            || self.cur_ext_format != fmt_props.external_format
        {
            self.rebuild_pipeline(&fmt_props)?;
        }

        if self.cache.len() >= MAX_AHB_CACHE {
            let oldest = self
                .cache
                .iter()
                .enumerate()
                .filter(|(_, e)| e.last_frame.saturating_add(3) <= self.frame_seq)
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
                unsafe {
                    let _ = self.device.device_wait_idle();
                }
                self.clear_cache();
            }
        }

        let use_ext = fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let mut ext_mem = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let mut ext_fmt =
            vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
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
        if use_ext {
            img_ci = img_ci.push_next(&mut ext_fmt);
        }

        let image = unsafe {
            self.device
                .create_image(&img_ci, None)
                .map_err(|e| format!("exp create_image err={}", e.as_raw()))?
        };
        let mem_idx = pick_ahb_mem(&self.mem_props, mem_bits)
            .ok_or_else(|| "exp no valid AHB mem type".to_string())?;
        let mut imp = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(frame.ahb_ptr() as *mut vk::AHardwareBuffer);
        let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let memory = unsafe {
            self.device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(alloc_size)
                        .memory_type_index(mem_idx)
                        .push_next(&mut imp)
                        .push_next(&mut ded),
                    None,
                )
                .map_err(|e| format!("exp alloc_ahb err={}", e.as_raw()))?
        };
        unsafe {
            self.device
                .bind_image_memory(image, memory, 0)
                .map_err(|e| format!("exp bind_mem err={}", e.as_raw()))?;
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
        if self.use_ycbcr {
            v_ci = v_ci.push_next(&mut vy);
        }
        let view = unsafe {
            self.device
                .create_image_view(&v_ci, None)
                .map_err(|e| format!("exp view err={}", e.as_raw()))?
        };

        self.cache.push(CachedAhb {
            key,
            image,
            memory,
            view,
            initialized: true,
            last_frame: self.frame_seq,
        });
        Ok((image, view, false))
    }

    pub fn render_and_present(
        &mut self,
        prev_frame: Arc<DecodedVideoFrame>,
        curr_frame: Arc<DecodedVideoFrame>,
        blend_t: f32,
        fx: &ExportFxParams,
    ) -> Result<(), String> {
        let t0 = read_ticks();
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let slot = self.slot;
        let fence = self.fences[slot];
        let img_avail = self.img_avail_sems[slot];
        let cmd = self.cmds[slot];

        unsafe {
            let _ = self.device.wait_for_fences(&[fence], true, u64::MAX);
            let _ = self.device.reset_fences(&[fence]);
        }
        self.in_flight_frames[slot] = (None, None);

        let (prev_img, prev_view, prev_init) = self.prepare_ahb(&prev_frame)?;
        let (curr_img, curr_view, curr_init) = self.prepare_ahb(&curr_frame)?;
        let desc_set = self.desc_sets[slot];

        let di_prev = [vk::DescriptorImageInfo::default()
            .image_view(prev_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let di_curr = [vk::DescriptorImageInfo::default()
            .image_view(curr_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&di_prev),
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&di_curr),
                ],
                &[],
            );
        }

        let (sc_idx, _) = unsafe {
            self.swapchain_loader
                .acquire_next_image(self.swapchain, u64::MAX, img_avail, vk::Fence::null())
                .map_err(|e| format!("exp acquire err={}", e.as_raw()))?
        };
        let render_done = self.render_done_sems[sc_idx as usize];

        let u_scale = (curr_frame.width as f32 / curr_frame.ahb_width.max(1) as f32).clamp(0.01, 1.0);
        let v_scale = (curr_frame.height as f32 / curr_frame.ahb_height.max(1) as f32).clamp(0.01, 1.0);
        let vrot_mode = match curr_frame.rotation_deg.rem_euclid(360) {
            90 => 1.0,
            180 => 2.0,
            270 => 3.0,
            _ => 0.0,
        };
        let (disp_w, disp_h) =
            if curr_frame.rotation_deg.rem_euclid(360) == 90 || curr_frame.rotation_deg.rem_euclid(360) == 270 {
                (curr_frame.height as f32, curr_frame.width as f32)
            } else {
                (curr_frame.width as f32, curr_frame.height as f32)
            };
        let src_ar = disp_w / disp_h.max(1.0);
        let dst_ar = self.extent.width as f32 / self.extent.height.max(1) as f32;
        let (fit_x, fit_y) = if src_ar > dst_ar {
            (1.0, dst_ar / src_ar)
        } else {
            (src_ar / dst_ar, 1.0)
        };

        let auto_uv = curr_frame.is_sw_decoder
            && (self.cur_ext_format == 0x268 || curr_frame.ahb_format == 0x23 || curr_frame.ahb_format == 0x11);
        let uv_flag = match fx.uv_mode {
            1 => 1.0,
            2 => 0.0,
            _ => if auto_uv { 1.0 } else { 0.0 },
        };

        // Auto boost CAS sharpness slightly when upscaling (e.g. 1080p -> 4K)
        let upscaling = self.extent.width > curr_frame.width || self.extent.height > curr_frame.height;
        let eff_sharp = if upscaling { fx.sharpness.max(0.45) } else { fx.sharpness };

        let pc = ExportPushConstants {
            uv_crop: [u_scale, v_scale, fit_x, fit_y],
            fx_color: [fx.exposure, fx.contrast, fx.saturation, fx.vignette],
            fx_geom: [fx.zoom, fx.tilt_x, vrot_mode, uv_flag],
            fx_extra: [eff_sharp, fx.temp, fx.tilt_y, fx.lut_id as f32],
            fx_xform: [fx.pan_x, fx.pan_y, fx.rot_rad, blend_t.clamp(0.0, 1.0)],
            fx_wheels: fx.packed_wheels,
        };
        let pc_bytes = unsafe {
            core::slice::from_raw_parts(
                (&pc as *const ExportPushConstants) as *const u8,
                core::mem::size_of::<ExportPushConstants>(),
            )
        };

        unsafe {
            let _ = self.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty());
            let _ = self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            );

            let mk_bar = |img: vk::Image, init: bool| {
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(if init {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    })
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
            if prev_img == curr_img {
                let b = [mk_bar(curr_img, curr_init)];
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b,
                );
            } else {
                let b = [mk_bar(prev_img, prev_init), mk_bar(curr_img, curr_init)];
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b,
                );
            }

            self.device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.sc_fbs[sc_idx as usize])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.extent,
                    }),
                vk::SubpassContents::INLINE,
            );
            let sets = [desc_set];
            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &sets,
                &[],
            );
            self.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                pc_bytes,
            );
            self.device.cmd_draw(cmd, 6, 1, 0, 0);
            self.device.cmd_end_render_pass(cmd);
            let _ = self.device.end_command_buffer(cmd);

            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [render_done];
            let cmds = [cmd];
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages)
                        .command_buffers(&cmds)
                        .signal_semaphores(&sig_sems)],
                    fence,
                )
                .map_err(|e| format!("exp submit err={}", e.as_raw()))?;
            let scs = [self.swapchain];
            let idxs = [sc_idx];
            self.swapchain_loader
                .queue_present(
                    self.queue,
                    &vk::PresentInfoKHR::default()
                        .wait_semaphores(&sig_sems)
                        .swapchains(&scs)
                        .image_indices(&idxs),
                )
                .map_err(|e| format!("exp present err={}", e.as_raw()))?;
        }

        self.in_flight_frames[slot] = (Some(prev_frame), Some(curr_frame));
        self.slot = (slot + 1) % MAX_IN_FLIGHT;
        let dt_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
        klog::record_stage_us("EXP_GPU", dt_us);
        Ok(())
    }

    pub fn wait_idle_and_release_frames(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        for f in &mut self.in_flight_frames {
            *f = (None, None);
        }
    }
}

impl Drop for VulkanExportRenderer {
    fn drop(&mut self) {
        self.wait_idle_and_release_frames();
        self.destroy_bundle();
        unsafe {
            for &f in &self.fences {
                self.device.destroy_fence(f, None);
            }
            for &s in &self.img_avail_sems {
                self.device.destroy_semaphore(s, None);
            }
            for &s in &self.render_done_sems {
                self.device.destroy_semaphore(s, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            for &fb in &self.sc_fbs {
                self.device.destroy_framebuffer(fb, None);
            }
            for &v in &self.sc_views {
                self.device.destroy_image_view(v, None);
            }
            self.device.destroy_render_pass(self.render_pass, None);
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}
