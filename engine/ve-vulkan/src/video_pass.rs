use ash::vk;
use ve_diag::{KLevel, klog};
use ve_media::DecodedVideoFrame;

const VIDEO_VERT_SPV: &[u8] = include_bytes!("../shaders/video_quad_vert.spv");
const VIDEO_FRAG_SPV: &[u8] = include_bytes!("../shaders/video_quad_frag.spv");
const MAX_CACHED_AHBS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VideoPushConstants {
    pub rect: [f32; 4],
    pub viewport: [f32; 4],
    pub uv_crop: [f32; 4],
    pub fx_color: [f32; 4],
    pub fx_geom: [f32; 4],
    pub fx_extra: [f32; 4],
    pub fx_xform: [f32; 4],
    pub fx_wheels: [u32; 4],
}

fn bytes_to_spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pick_ahb_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(i);
        }
    }
    if type_bits != 0 {
        Some(type_bits.trailing_zeros())
    } else {
        None
    }
}

struct CachedAhbImage {
    key: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    desc_set: vk::DescriptorSet,
    initialized: bool,
    last_pts_us: i64,
    last_frame: u64,
}

pub struct PreparedVideoDraw {
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub desc_set: vk::DescriptorSet,
    pub image: vk::Image,
    pub ext_format: u64,
    pub already_initialized: bool,
    pub needs_foreign_acquire: bool,
}

pub struct VideoVulkanPass {
    ahb_loader: ash::android::external_memory_android_hardware_buffer::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    render_pass: vk::RenderPass,

    current_video_gen: u64,
    current_format: vk::Format,
    current_ext_format: u64,
    use_ycbcr: bool,

    ycbcr_conv: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    desc_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,

    cache: Vec<CachedAhbImage>,
    frame_seq: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_evicts: u64,
}

impl VideoVulkanPass {
    pub fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        render_pass: vk::RenderPass,
    ) -> Self {
        let ahb_loader =
            ash::android::external_memory_android_hardware_buffer::Device::new(instance, device);
        Self {
            ahb_loader,
            mem_props,
            render_pass,
            current_video_gen: 0,
            current_format: vk::Format::UNDEFINED,
            current_ext_format: 0,
            use_ycbcr: false,
            ycbcr_conv: vk::SamplerYcbcrConversion::null(),
            sampler: vk::Sampler::null(),
            desc_set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            desc_pool: vk::DescriptorPool::null(),
            cache: Vec::with_capacity(MAX_CACHED_AHBS),
            frame_seq: 0,
            cache_hits: 0,
            cache_misses: 0,
            cache_evicts: 0,
        }
    }

    fn clear_cache(&mut self, device: &ash::Device) {
        unsafe {
            for e in self.cache.drain(..) {
                device.destroy_image_view(e.view, None);
                device.destroy_image(e.image, None);
                device.free_memory(e.memory, None);
            }
            if self.desc_pool != vk::DescriptorPool::null() {
                let _ = device.reset_descriptor_pool(
                    self.desc_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                );
            }
        }
    }

    fn evict_one_lru_zero_stall(&mut self, device: &ash::Device) -> bool {
        // Only evict slots guaranteed finished by GPU (>= 3 frames ago; MAX_FRAMES_IN_FLIGHT = 2)
        let oldest = self
            .cache
            .iter()
            .enumerate()
            .filter(|(_, e)| e.last_frame.saturating_add(3) <= self.frame_seq)
            .min_by_key(|(_, e)| e.last_frame)
            .map(|(i, _)| i);

        let Some(idx) = oldest else {
            return false;
        };

        let old = self.cache.swap_remove(idx);
        unsafe {
            let _ = device.free_descriptor_sets(self.desc_pool, &[old.desc_set]);
            device.destroy_image_view(old.view, None);
            device.destroy_image(old.image, None);
            device.free_memory(old.memory, None);
        }
        self.cache_evicts += 1;
        true
    }

    fn destroy_pipeline_bundle(&mut self, device: &ash::Device) {
        self.clear_cache(device);
        unsafe {
            if self.desc_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.desc_pool, None);
                self.desc_pool = vk::DescriptorPool::null();
            }
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
                self.pipeline_layout = vk::PipelineLayout::null();
            }
            if self.desc_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.desc_set_layout, None);
                self.desc_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.sampler != vk::Sampler::null() {
                device.destroy_sampler(self.sampler, None);
                self.sampler = vk::Sampler::null();
            }
            if self.ycbcr_conv != vk::SamplerYcbcrConversion::null() {
                device.destroy_sampler_ycbcr_conversion(self.ycbcr_conv, None);
                self.ycbcr_conv = vk::SamplerYcbcrConversion::null();
            }
        }
    }

    fn rebuild_pipeline_bundle(
        &mut self,
        device: &ash::Device,
        fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    ) -> Result<(), String> {
        unsafe {
            let _ = device.device_wait_idle();
        }
        self.destroy_pipeline_bundle(device);

        let use_ext_fmt =
            fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let need_ycbcr = use_ext_fmt
            || fmt_props.suggested_ycbcr_model != vk::SamplerYcbcrModelConversion::RGB_IDENTITY;

        let linear_ok = if need_ycbcr {
            fmt_props
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER)
        } else {
            fmt_props
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        };
        let filter = if linear_ok {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };

        let ycbcr_conv = if need_ycbcr {
            let mut ext_fmt =
                vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
            let mut conv_ci = vk::SamplerYcbcrConversionCreateInfo::default()
                .format(fmt_props.format)
                .ycbcr_model(fmt_props.suggested_ycbcr_model)
                .ycbcr_range(fmt_props.suggested_ycbcr_range)
                .components(fmt_props.sampler_ycbcr_conversion_components)
                .x_chroma_offset(fmt_props.suggested_x_chroma_offset)
                .y_chroma_offset(fmt_props.suggested_y_chroma_offset)
                .chroma_filter(filter)
                .force_explicit_reconstruction(false);
            if use_ext_fmt {
                conv_ci = conv_ci.push_next(&mut ext_fmt);
            }
            unsafe {
                device
                    .create_sampler_ycbcr_conversion(&conv_ci, None)
                    .map_err(|e| format!("create_sampler_ycbcr_conversion err={}", e.as_raw()))?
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
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(false)
            .compare_enable(false)
            .unnormalized_coordinates(false);
        if need_ycbcr {
            samp_ci = samp_ci.push_next(&mut samp_ycbcr);
        }
        let sampler = unsafe {
            device
                .create_sampler(&samp_ci, None)
                .map_err(|e| format!("create_sampler err={}", e.as_raw()))?
        };

        let immut_samplers = [sampler];
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&immut_samplers)];
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let desc_set_layout = unsafe {
            device
                .create_descriptor_set_layout(&dsl_ci, None)
                .map_err(|e| format!("create_descriptor_set_layout err={}", e.as_raw()))?
        };

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: core::mem::size_of::<VideoPushConstants>() as u32,
        }];
        let set_layouts = [desc_set_layout];
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&pl_ci, None)
                .map_err(|e| format!("video pipeline_layout err={}", e.as_raw()))?
        };

        let vert_words = bytes_to_spv_words(VIDEO_VERT_SPV);
        let frag_words = bytes_to_spv_words(VIDEO_FRAG_SPV);
        let vert_mod = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_words), None)
                .map_err(|e| format!("video vert_mod err={}", e.as_raw()))?
        };
        let frag_mod = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_words), None)
                .map_err(|e| format!("video frag_mod err={}", e.as_raw()))?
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
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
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
            .layout(pipeline_layout)
            .render_pass(self.render_pass)
            .subpass(0)];

        let pipeline = unsafe {
            device
                .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
                .map_err(|(_, e)| format!("video create_graphics_pipelines err={}", e.as_raw()))?[0]
        };
        unsafe {
            device.destroy_shader_module(vert_mod, None);
            device.destroy_shader_module(frag_mod, None);
        }

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: (MAX_CACHED_AHBS as u32) + 8,
        }];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets((MAX_CACHED_AHBS as u32) + 8)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe {
            device
                .create_descriptor_pool(&dp_ci, None)
                .map_err(|e| format!("video create_descriptor_pool err={}", e.as_raw()))?
        };

        self.ycbcr_conv = ycbcr_conv;
        self.sampler = sampler;
        self.desc_set_layout = desc_set_layout;
        self.pipeline_layout = pipeline_layout;
        self.pipeline = pipeline;
        self.desc_pool = desc_pool;
        self.current_format = fmt_props.format;
        self.current_ext_format = fmt_props.external_format;
        self.use_ycbcr = need_ycbcr;

        klog::log(
            KLevel::Info,
            "VK-VID",
            &format!(
                "Zero-Copy CAS+ACES Pipeline built | fmt={} extFmt=0x{:x} ycbcr={} lin={} LRU={}",
                fmt_props.format.as_raw(),
                fmt_props.external_format,
                need_ycbcr,
                linear_ok,
                MAX_CACHED_AHBS
            ),
        );
        Ok(())
    }

    pub fn prepare_frame(
        &mut self,
        device: &ash::Device,
        frame: &DecodedVideoFrame,
    ) -> Result<PreparedVideoDraw, String> {
        self.frame_seq = self.frame_seq.wrapping_add(1);

        if frame.video_gen != self.current_video_gen {
            unsafe {
                let _ = device.device_wait_idle();
            }
            self.clear_cache(device);
            self.current_video_gen = frame.video_gen;
            self.cache_hits = 0;
            self.cache_misses = 0;
            self.cache_evicts = 0;
        }

        let key = frame.ahb_key();
        if let Some(entry) = self.cache.iter_mut().find(|e| e.key == key) {
            self.cache_hits += 1;
            entry.last_frame = self.frame_seq;
            let was_init = entry.initialized;
            let content_changed = !was_init || entry.last_pts_us != frame.pts_us;
            entry.initialized = true;
            entry.last_pts_us = frame.pts_us;
            return Ok(PreparedVideoDraw {
                pipeline: self.pipeline,
                pipeline_layout: self.pipeline_layout,
                desc_set: entry.desc_set,
                image: entry.image,
                ext_format: self.current_ext_format,
                already_initialized: was_init,
                needs_foreign_acquire: content_changed,
            });
        }

        let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let (alloc_size, mem_type_bits) = {
            let mut ahb_props =
                vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
            unsafe {
                self.ahb_loader
                    .get_android_hardware_buffer_properties(
                        frame.ahb_ptr() as *const vk::AHardwareBuffer,
                        &mut ahb_props,
                    )
                    .map_err(|e| format!("get_ahb_properties err={}", e.as_raw()))?;
            }
            (ahb_props.allocation_size, ahb_props.memory_type_bits)
        };

        if self.pipeline == vk::Pipeline::null()
            || self.current_format != fmt_props.format
            || self.current_ext_format != fmt_props.external_format
        {
            self.rebuild_pipeline_bundle(device, &fmt_props)?;
        }

        if self.cache.len() >= MAX_CACHED_AHBS && !self.evict_one_lru_zero_stall(device) {
            unsafe {
                let _ = device.device_wait_idle();
            }
            self.clear_cache(device);
        }

        let use_ext_fmt =
            fmt_props.format == vk::Format::UNDEFINED && fmt_props.external_format != 0;
        let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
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
            .push_next(&mut ext_mem_img);
        if use_ext_fmt {
            img_ci = img_ci.push_next(&mut ext_fmt);
        }

        let image = unsafe {
            device
                .create_image(&img_ci, None)
                .map_err(|e| format!("video create_image err={}", e.as_raw()))?
        };

        let mem_idx = pick_ahb_memory_type(&self.mem_props, mem_type_bits)
            .ok_or_else(|| "No valid memory type for AHardwareBuffer".to_string())?;
        let mut import_info = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(frame.ahb_ptr() as *mut vk::AHardwareBuffer);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(mem_idx)
            .push_next(&mut import_info)
            .push_next(&mut dedicated_info);
        let memory = unsafe {
            device
                .allocate_memory(&alloc_ci, None)
                .map_err(|e| format!("video import_ahb allocate_memory err={}", e.as_raw()))?
        };
        unsafe {
            device
                .bind_image_memory(image, memory, 0)
                .map_err(|e| format!("video bind_image_memory err={}", e.as_raw()))?;
        }

        let mut view_ycbcr = vk::SamplerYcbcrConversionInfo::default().conversion(self.ycbcr_conv);
        let mut view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(fmt_props.format)
            .components(vk::ComponentMapping::default())
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        if self.use_ycbcr {
            view_ci = view_ci.push_next(&mut view_ycbcr);
        }
        let view = unsafe {
            device
                .create_image_view(&view_ci, None)
                .map_err(|e| format!("video create_image_view err={}", e.as_raw()))?
        };

        let layouts = [self.desc_set_layout];
        let ds_ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        let desc_set = unsafe {
            device
                .allocate_descriptor_sets(&ds_ai)
                .map_err(|e| format!("video allocate_descriptor_sets err={}", e.as_raw()))?[0]
        };

        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write_ds = [vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info)];
        unsafe {
            device.update_descriptor_sets(&write_ds, &[]);
        }

        self.cache_misses += 1;
        if self.cache_misses <= 16 || self.cache_misses % 32 == 0 {
            let total = (self.cache_hits + self.cache_misses).max(1);
            let hit_pct = (self.cache_hits as f64 * 100.0) / total as f64;
            klog::log(
                KLevel::Info,
                "VK-VID",
                &format!(
                    "AHB Cache {}/{} id=0x{:x} ({}x{}, ext=0x{:x}) | hit={:.1}% evict={}",
                    self.cache.len() + 1,
                    MAX_CACHED_AHBS,
                    key,
                    frame.width,
                    frame.height,
                    self.current_ext_format,
                    hit_pct,
                    self.cache_evicts
                ),
            );
        }

        self.cache.push(CachedAhbImage {
            key,
            image,
            memory,
            view,
            desc_set,
            initialized: true,
            last_pts_us: frame.pts_us,
            last_frame: self.frame_seq,
        });

        Ok(PreparedVideoDraw {
            pipeline: self.pipeline,
            pipeline_layout: self.pipeline_layout,
            desc_set,
            image,
            ext_format: self.current_ext_format,
            already_initialized: false,
            needs_foreign_acquire: true,
        })
    }

    pub fn cache_metrics(&self) -> (f32, u32) {
        let total = (self.cache_hits + self.cache_misses).max(1);
        let pct = ((self.cache_hits as f64 * 100.0) / total as f64) as f32;
        (pct, self.cache.len() as u32)
    }

    pub fn release_cache_if_nonempty(&mut self, device: &ash::Device) {
        if !self.cache.is_empty() {
            let cnt = self.cache.len();
            unsafe {
                let _ = device.device_wait_idle();
            }
            self.clear_cache(device);
            self.current_video_gen = 0;
            self.cache_hits = 0;
            self.cache_misses = 0;
            self.cache_evicts = 0;
            klog::log(
                KLevel::Info,
                "VK-VID",
                &format!("Released {cnt} cached AHB VRAM slots on media unload"),
            );
        }
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.destroy_pipeline_bundle(device);
    }
}
