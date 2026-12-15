use crate::vfi_weights::{DsBlockSpans, LayerSpan, MagmaVfiWeights};
use ash::vk;
use ve_diag::{KLevel, klog};

const VFI_CONV3X3_IMG_SPV: &[u8] = include_bytes!("../shaders/vfi_conv3x3_img_comp.spv");
const VFI_CONV3X3_SPV: &[u8] = include_bytes!("../shaders/vfi_conv3x3_comp.spv");
const VFI_DW3X3_SPV: &[u8] = include_bytes!("../shaders/vfi_dw3x3_comp.spv");
const VFI_PW1X1_SPV: &[u8] = include_bytes!("../shaders/vfi_pw1x1_comp.spv");
const VFI_ATTN_RED_SPV: &[u8] = include_bytes!("../shaders/vfi_attn_reduce_comp.spv");
const VFI_ATTN_APP_SPV: &[u8] = include_bytes!("../shaders/vfi_attn_apply_comp.spv");
const VFI_STATE_WARP_SPV: &[u8] = include_bytes!("../shaders/vfi_state_warp_comp.spv");
const VFI_HEAD_OUT_SPV: &[u8] = include_bytes!("../shaders/vfi_head_out_comp.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[inline]
fn div_ceil(n: u32, d: u32) -> u32 {
    (n + d - 1) / d
}

#[inline]
fn u32_bytes(slice: &[u32]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) }
}

fn pick_mem(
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

fn create_comp_pipeline(
    device: &ash::Device,
    spv: &[u8],
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, String> {
    let words = spv_words(spv);
    let sm = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("vfi sm err={}", e.as_raw()))?
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(sm)
        .name(c"main");
    let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let res = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    unsafe { device.destroy_shader_module(sm, None); }
    res.map(|v| v[0]).map_err(|(_, e)| format!("vfi cpipe err={}", e.as_raw()))
}

pub struct VfiImgTarget {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub fb: vk::Framebuffer,
    pub extent: vk::Extent2D,
}

fn create_img_target(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    w: u32,
    h: u32,
    fmt: vk::Format,
    usage: vk::ImageUsageFlags,
    rp: Option<vk::RenderPass>,
) -> Result<VfiImgTarget, String> {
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
            .map_err(|e| format!("vfi img err={}", e.as_raw()))?
    };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mt = pick_mem(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::empty(),
    )
    .ok_or_else(|| "vfi no DEVICE_LOCAL img mem".to_string())?;
    let memory = unsafe {
        device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
            .map_err(|e| format!("vfi img alloc err={}", e.as_raw()))?
    };
    unsafe {
        device
            .bind_image_memory(image, memory, 0)
            .map_err(|e| format!("vfi img bind err={}", e.as_raw()))?;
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
            .map_err(|e| format!("vfi view err={}", e.as_raw()))?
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
                .map_err(|e| format!("vfi fb err={}", e.as_raw()))?
        }
    } else {
        vk::Framebuffer::null()
    };
    Ok(VfiImgTarget {
        image,
        memory,
        view,
        fb,
        extent: vk::Extent2D { width: w, height: h },
    })
}

fn destroy_img_target(device: &ash::Device, t: &VfiImgTarget) {
    unsafe {
        if t.fb != vk::Framebuffer::null() {
            device.destroy_framebuffer(t.fb, None);
        }
        device.destroy_image_view(t.view, None);
        device.destroy_image(t.image, None);
        device.free_memory(t.memory, None);
    }
}

struct ArenaLayout {
    f0: [u32; 2],
    f1: [u32; 2],
    f2: [u32; 2],
    st2: u32,
    st1: u32,
    work: u32,
    d0: u32,
    tmp: u32,
    total_floats: u32,
}

impl ArenaLayout {
    fn compute(w0: u32, h0: u32) -> Self {
        let p0 = w0 * h0;
        let p1 = (w0 / 2) * (h0 / 2);
        let p2 = (w0 / 4) * (h0 / 4);
        let mut cur = 0u32;
        let mut alloc = |n: u32| -> u32 {
            let off = cur;
            cur += n;
            off
        };
        let f0_0 = alloc(24 * p0);
        let f1_0 = alloc(48 * p1);
        let f2_0 = alloc(96 * p2);
        let f0_1 = alloc(24 * p0);
        let f1_1 = alloc(48 * p1);
        let f2_1 = alloc(96 * p2);
        let st2 = alloc(8 * p2);
        let st1 = alloc(8 * p1);
        let work = alloc(56 * p0); // >= L2 workspace (776*p2 + 2400) & L1 workspace (176*p1) & cat_l0 (56*p0)
        let d0 = alloc(32 * p0);
        let tmp = alloc(32 * p0);
        Self {
            f0: [f0_0, f0_1],
            f1: [f1_0, f1_1],
            f2: [f2_0, f2_1],
            st2,
            st1,
            work,
            d0,
            tmp,
            total_floats: cur,
        }
    }
}

pub struct VfiVulkanNet {
    pub w0: u32,
    pub h0: u32,
    pub w1: u32,
    pub h1: u32,
    pub w2: u32,
    pub h2: u32,

    weights: MagmaVfiWeights,
    lay: ArenaLayout,

    pub rgb: [VfiImgTarget; 2],
    pub bank_key: [(u64, i64); 2],
    pub out_flow: VfiImgTarget,
    pub out_res: VfiImgTarget,

    weights_buf: vk::Buffer,
    weights_mem: vk::DeviceMemory,
    arena_buf: vk::Buffer,
    arena_mem: vk::DeviceMemory,

    dsl_ssbo: vk::DescriptorSetLayout,
    dsl_img_in: vk::DescriptorSetLayout,
    dsl_head_out: vk::DescriptorSetLayout,
    pl_ssbo: vk::PipelineLayout,
    pl_img_in: vk::PipelineLayout,
    pl_head_out: vk::PipelineLayout,

    pipe_img_in: vk::Pipeline,
    pipe_conv3x3: vk::Pipeline,
    pipe_dw3x3: vk::Pipeline,
    pipe_pw1x1: vk::Pipeline,
    pipe_attn_red: vk::Pipeline,
    pipe_attn_app: vk::Pipeline,
    pipe_state_warp: vk::Pipeline,
    pipe_head_out: vk::Pipeline,

    desc_pool: vk::DescriptorPool,
    ds_ssbo: vk::DescriptorSet,
    ds_img_in: [vk::DescriptorSet; 2],
    ds_head_out: [vk::DescriptorSet; 2], // [0]=(rgb0,rgb1), [1]=(rgb1,rgb0)
}

impl VfiVulkanNet {
    pub fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        lin_sampler: vk::Sampler,
        rp_rgba8: vk::RenderPass,
        src_w: u32,
        src_h: u32,
    ) -> Result<Self, String> {
        let (w0, h0) = if src_w >= src_h { (256u32, 144u32) } else { (144u32, 256u32) };
        let (w1, h1) = (w0 / 2, h0 / 2);
        let (w2, h2) = (w0 / 4, h0 / 4);

        let weights = MagmaVfiWeights::load_embedded()?;
        let lay = ArenaLayout::compute(w0, h0);

        let cs = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let ss = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let rgb = [
            create_img_target(device, mem_props, w0, h0, vk::Format::R8G8B8A8_UNORM, cs, Some(rp_rgba8))?,
            create_img_target(device, mem_props, w0, h0, vk::Format::R8G8B8A8_UNORM, cs, Some(rp_rgba8))?,
        ];
        let out_flow = create_img_target(device, mem_props, w0, h0, vk::Format::R16G16B16A16_SFLOAT, ss, None)?;
        let out_res = create_img_target(device, mem_props, w0, h0, vk::Format::R16G16B16A16_SFLOAT, ss, None)?;

        // Upload FP32 weights once into unified HOST_VISIBLE|COHERENT SSBO
        let w_bytes = (weights.data_f32.len() * 4) as u64;
        let weights_buf = unsafe {
            device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(w_bytes)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| format!("vfi wbuf err={}", e.as_raw()))?
        };
        let w_req = unsafe { device.get_buffer_memory_requirements(weights_buf) };
        let w_mt = pick_mem(
            mem_props,
            w_req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or_else(|| "vfi no HOST_VISIBLE weights mem".to_string())?;
        let weights_mem = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(w_req.size)
                        .memory_type_index(w_mt),
                    None,
                )
                .map_err(|e| format!("vfi walloc err={}", e.as_raw()))?
        };
        unsafe {
            device
                .bind_buffer_memory(weights_buf, weights_mem, 0)
                .map_err(|e| format!("vfi wbind err={}", e.as_raw()))?;
            let ptr = device
                .map_memory(weights_mem, 0, w_bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("vfi wmap err={}", e.as_raw()))? as *mut f32;
            core::ptr::copy_nonoverlapping(weights.data_f32.as_ptr(), ptr, weights.data_f32.len());
            device.unmap_memory(weights_mem);
        }

        // Allocate DEVICE_LOCAL Feature Arena SSBO (~30.4 MB)
        let a_bytes = (lay.total_floats as u64) * 4;
        let arena_buf = unsafe {
            device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(a_bytes)
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_SRC
                                | vk::BufferUsageFlags::TRANSFER_DST,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| format!("vfi abuf err={}", e.as_raw()))?
        };
        let a_req = unsafe { device.get_buffer_memory_requirements(arena_buf) };
        let a_mt = pick_mem(
            mem_props,
            a_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or_else(|| "vfi no DEVICE_LOCAL arena mem".to_string())?;
        let arena_mem = unsafe {
            device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(a_req.size)
                        .memory_type_index(a_mt),
                    None,
                )
                .map_err(|e| format!("vfi aalloc err={}", e.as_raw()))?
        };
        unsafe {
            device
                .bind_buffer_memory(arena_buf, arena_mem, 0)
                .map_err(|e| format!("vfi abind err={}", e.as_raw()))?;
        }

        let imm = [lin_sampler];
        let b_ssbo = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let b_img_in = [
            b_ssbo[0],
            b_ssbo[1],
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&imm),
        ];
        let b_head_out = [
            b_ssbo[0],
            b_ssbo[1],
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&imm),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&imm),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];

        let dsl_ssbo = unsafe {
            device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b_ssbo), None)
                .map_err(|e| format!("vfi dsl_ssbo err={}", e.as_raw()))?
        };
        let dsl_img_in = unsafe {
            device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b_img_in), None)
                .map_err(|e| format!("vfi dsl_img err={}", e.as_raw()))?
        };
        let dsl_head_out = unsafe {
            device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b_head_out), None)
                .map_err(|e| format!("vfi dsl_ho err={}", e.as_raw()))?
        };

        let pc48 = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 48 }];
        let pc32 = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 32 }];
        let pc24 = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 24 }];

        let pl_ssbo = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl_ssbo])
                        .push_constant_ranges(&pc48),
                    None,
                )
                .map_err(|e| format!("vfi pl_ssbo err={}", e.as_raw()))?
        };
        let pl_img_in = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl_img_in])
                        .push_constant_ranges(&pc32),
                    None,
                )
                .map_err(|e| format!("vfi pl_img err={}", e.as_raw()))?
        };
        let pl_head_out = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl_head_out])
                        .push_constant_ranges(&pc24),
                    None,
                )
                .map_err(|e| format!("vfi pl_ho err={}", e.as_raw()))?
        };

        let pipe_img_in = create_comp_pipeline(device, VFI_CONV3X3_IMG_SPV, pl_img_in)?;
        let pipe_conv3x3 = create_comp_pipeline(device, VFI_CONV3X3_SPV, pl_ssbo)?;
        let pipe_dw3x3 = create_comp_pipeline(device, VFI_DW3X3_SPV, pl_ssbo)?;
        let pipe_pw1x1 = create_comp_pipeline(device, VFI_PW1X1_SPV, pl_ssbo)?;
        let pipe_attn_red = create_comp_pipeline(device, VFI_ATTN_RED_SPV, pl_ssbo)?;
        let pipe_attn_app = create_comp_pipeline(device, VFI_ATTN_APP_SPV, pl_ssbo)?;
        let pipe_state_warp = create_comp_pipeline(device, VFI_STATE_WARP_SPV, pl_ssbo)?;
        let pipe_head_out = create_comp_pipeline(device, VFI_HEAD_OUT_SPV, pl_head_out)?;

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 10 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 6 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 4 },
        ];
        let desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(5).pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("vfi dp err={}", e.as_raw()))?
        };
        let sets = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[dsl_ssbo, dsl_img_in, dsl_img_in, dsl_head_out, dsl_head_out]),
                )
                .map_err(|e| format!("vfi dsets err={}", e.as_raw()))?
        };
        let ds_ssbo = sets[0];
        let ds_img_in = [sets[1], sets[2]];
        let ds_head_out = [sets[3], sets[4]];

        let bi_w = [vk::DescriptorBufferInfo::default().buffer(weights_buf).offset(0).range(vk::WHOLE_SIZE)];
        let bi_a = [vk::DescriptorBufferInfo::default().buffer(arena_buf).offset(0).range(vk::WHOLE_SIZE)];
        let di_r0 = [vk::DescriptorImageInfo::default().image_view(rgb[0].view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let di_r1 = [vk::DescriptorImageInfo::default().image_view(rgb[1].view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let di_fl = [vk::DescriptorImageInfo::default().image_view(out_flow.view).image_layout(vk::ImageLayout::GENERAL)];
        let di_rs = [vk::DescriptorImageInfo::default().image_view(out_res.view).image_layout(vk::ImageLayout::GENERAL)];

        unsafe {
            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default().dst_set(ds_ssbo).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                    vk::WriteDescriptorSet::default().dst_set(ds_ssbo).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_a),

                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[0]).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[0]).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_a),
                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[0]).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r0),

                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[1]).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[1]).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_a),
                    vk::WriteDescriptorSet::default().dst_set(ds_img_in[1]).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r1),

                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_a),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r0),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r1),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&di_fl),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[0]).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&di_rs),

                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_a),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r1),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&di_r0),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&di_fl),
                    vk::WriteDescriptorSet::default().dst_set(ds_head_out[1]).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&di_rs),
                ],
                &[],
            );
        }

        klog::log(
            KLevel::Info,
            "VFI-NN",
            &format!(
                "MagmaFlow-Nano v1 Offline Vulkan Compute READY | {}x{}->{}x{}->{}x{} | W={:.0}KB Arena={:.1}MB (94 tensors)",
                w0, h0, w1, h1, w2, h2, w_bytes as f64 / 1024.0, a_bytes as f64 / (1024.0 * 1024.0)
            ),
        );

        Ok(Self {
            w0,
            h0,
            w1,
            h1,
            w2,
            h2,
            weights,
            lay,
            rgb,
            bank_key: [(0, i64::MIN); 2],
            out_flow,
            out_res,
            weights_buf,
            weights_mem,
            arena_buf,
            arena_mem,
            dsl_ssbo,
            dsl_img_in,
            dsl_head_out,
            pl_ssbo,
            pl_img_in,
            pl_head_out,
            pipe_img_in,
            pipe_conv3x3,
            pipe_dw3x3,
            pipe_pw1x1,
            pipe_attn_red,
            pipe_attn_app,
            pipe_state_warp,
            pipe_head_out,
            desc_pool,
            ds_ssbo,
            ds_img_in,
            ds_head_out,
        })
    }

    #[inline]
    fn bar_comp(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    fn dispatch_ds(&self, device: &ash::Device, cmd: vk::CommandBuffer, sp: DsBlockSpans, x_off: u32, ch: u32, w: u32, h: u32) {
        let gx = div_ceil(w, 8);
        let gy = div_ceil(h, 8);
        let pc_dw = [sp.dw.w_off, sp.dw.b_off, x_off, self.lay.tmp, ch, w, h, 1];
        let pc_pw = [sp.pw.w_off, sp.pw.b_off, self.lay.tmp, x_off, x_off, ch, ch, w, h, 2, 0, 0];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_dw3x3);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_ssbo, 0, &[self.ds_ssbo], &[]);
            device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_dw));
            device.cmd_dispatch(cmd, gx, gy, ch);
            self.bar_comp(device, cmd);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_pw1x1);
            device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_pw));
            device.cmd_dispatch(cmd, gx, gy, ch);
            self.bar_comp(device, cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_pw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        sp: LayerSpan,
        in_off: u32,
        out_off: u32,
        in_c: u32,
        out_c: u32,
        w: u32,
        h: u32,
        flags: u32,
    ) {
        let pc = [sp.w_off, sp.b_off, in_off, 0, out_off, in_c, out_c, w, h, flags, 0, 0];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_pw1x1);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_ssbo, 0, &[self.ds_ssbo], &[]);
            device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc));
            device.cmd_dispatch(cmd, div_ceil(w, 8), div_ceil(h, 8), out_c);
            self.bar_comp(device, cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_conv3x3(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        sp: LayerSpan,
        in_off: u32,
        out_off: u32,
        in_c: u32,
        out_c: u32,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        stride: u32,
    ) {
        let pc = [sp.w_off, sp.b_off, in_off, out_off, in_c, out_c, in_w, in_h, out_w, out_h, stride, 1];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_conv3x3);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_ssbo, 0, &[self.ds_ssbo], &[]);
            device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc));
            device.cmd_dispatch(cmd, div_ceil(out_w, 8), div_ceil(out_h, 8), out_c);
            self.bar_comp(device, cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_state_warp(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        mode: u32,
        in_off: u32,
        aux_off: u32,
        out_off: u32,
        ch: u32,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        aux_ch_off: u32,
        gz: u32,
    ) {
        let pc = [mode, in_off, aux_off, out_off, ch, src_w, src_h, dst_w, dst_h, aux_ch_off, 0, 0];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_state_warp);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_ssbo, 0, &[self.ds_ssbo], &[]);
            device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc));
            device.cmd_dispatch(cmd, div_ceil(dst_w, 8), div_ceil(dst_h, 8), gz);
            self.bar_comp(device, cmd);
        }
    }

    /// Runs the 3-level MagmaFlow-Nano encoder on `rgb[bank]` -> `f0[bank]`, `f1[bank]`, `f2[bank]`.
    pub fn record_encode(&self, device: &ash::Device, cmd: vk::CommandBuffer, bank: usize) {
        let pc_in = [
            self.weights.enc_l0_in.w_off,
            self.weights.enc_l0_in.b_off,
            self.lay.f0[bank],
            24,
            self.w0,
            self.h0,
            0,
            0,
        ];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_img_in);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_img_in, 0, &[self.ds_img_in[bank]], &[]);
            device.cmd_push_constants(cmd, self.pl_img_in, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_in));
            device.cmd_dispatch(cmd, div_ceil(self.w0, 8), div_ceil(self.h0, 8), 1);
            self.bar_comp(device, cmd);
        }
        for b in self.weights.enc_l0_b {
            self.dispatch_ds(device, cmd, b, self.lay.f0[bank], 24, self.w0, self.h0);
        }

        self.dispatch_conv3x3(
            device, cmd, self.weights.enc_l1_in,
            self.lay.f0[bank], self.lay.f1[bank],
            24, 48, self.w0, self.h0, self.w1, self.h1, 2,
        );
        for b in self.weights.enc_l1_b {
            self.dispatch_ds(device, cmd, b, self.lay.f1[bank], 48, self.w1, self.h1);
        }

        self.dispatch_conv3x3(
            device, cmd, self.weights.enc_l2_in,
            self.lay.f1[bank], self.lay.f2[bank],
            48, 96, self.w1, self.h1, self.w2, self.h2, 2,
        );
        for b in self.weights.enc_l2_b {
            self.dispatch_ds(device, cmd, b, self.lay.f2[bank], 96, self.w2, self.h2);
        }
    }

    /// Runs L2 CoordLinCrossAttn + 3-Level Warping Decoder -> RGBA16F `out_flow` & `out_res`.
    pub fn record_decode_and_head(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        prev_bank: usize,
        curr_bank: usize,
    ) {
        let p0 = self.w0 * self.h0;
        let p1 = self.w1 * self.h1;
        let p2 = self.w2 * self.h2;

        // === Stage L2 Workspace inside `self.lay.work` ===
        let cat_l2 = self.lay.work;
        let a01_off = cat_l2 + 192 * p2;
        let a10_off = cat_l2 + 240 * p2;
        let q_off = cat_l2 + 288 * p2;
        let k_off = q_off + 96 * p2;
        let v_off = k_off + 96 * p2;
        let attn_tmp = v_off + 96 * p2;
        let d2_off = attn_tmp + 96 * p2;
        let h2_off = d2_off + 96 * p2;
        let kv_off = h2_off + 8 * p2;
        let ks_off = kv_off + 4 * 24 * 24;

        // DMA copy f2[prev_bank] & f2[curr_bank] into contiguous [f2_0, f2_1, a01, a10]
        let f2_bytes = (96 * p2 as u64) * 4;
        unsafe {
            let mb_pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &mb_pre,
                &[],
                &[],
            );
            device.cmd_copy_buffer(
                cmd,
                self.arena_buf,
                self.arena_buf,
                &[
                    vk::BufferCopy {
                        src_offset: (self.lay.f2[prev_bank] as u64) * 4,
                        dst_offset: (cat_l2 as u64) * 4,
                        size: f2_bytes,
                    },
                    vk::BufferCopy {
                        src_offset: (self.lay.f2[curr_bank] as u64) * 4,
                        dst_offset: ((cat_l2 + 96 * p2) as u64) * 4,
                        size: f2_bytes,
                    },
                ],
            );
            let mb_post = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb_post,
                &[],
                &[],
            );
        }

        // Cross-Attention direction helper: Q from q_src, K/V from kv_src -> out_dst (48 ch)
        let run_cross_attn = |q_src: u32, kv_src: u32, out_dst: u32| {
            self.dispatch_pw(device, cmd, self.weights.attn_q, q_src, q_off, 100, 96, self.w2, self.h2, 4);
            self.dispatch_pw(device, cmd, self.weights.attn_k, kv_src, k_off, 100, 96, self.w2, self.h2, 4);
            self.dispatch_pw(device, cmd, self.weights.attn_v, kv_src, v_off, 100, 96, self.w2, self.h2, 4);

            let pc_red = [k_off, v_off, kv_off, ks_off, p2, 4, 24, 0];
            let pc_app = [q_off, kv_off, ks_off, attn_tmp, self.w2, self.h2, 4, 24];
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_attn_red);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_ssbo, 0, &[self.ds_ssbo], &[]);
                device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_red));
                device.cmd_dispatch(cmd, 3, 3, 4);
                self.bar_comp(device, cmd);

                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_attn_app);
                device.cmd_push_constants(cmd, self.pl_ssbo, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_app));
                device.cmd_dispatch(cmd, div_ceil(self.w2, 8), div_ceil(self.h2, 8), 4);
                self.bar_comp(device, cmd);
            }
            self.dispatch_pw(device, cmd, self.weights.attn_out, attn_tmp, out_dst, 96, 48, self.w2, self.h2, 1);
        };
        run_cross_attn(self.lay.f2[prev_bank], self.lay.f2[curr_bank], a01_off);
        run_cross_attn(self.lay.f2[curr_bank], self.lay.f2[prev_bank], a10_off);

        // Decoder L2
        self.dispatch_pw(device, cmd, self.weights.dec_l2_in, cat_l2, d2_off, 288, 96, self.w2, self.h2, 1);
        for b in self.weights.dec_l2_b {
            self.dispatch_ds(device, cmd, b, d2_off, 96, self.w2, self.h2);
        }
        self.dispatch_pw(device, cmd, self.weights.dec_l2_head, d2_off, h2_off, 96, 8, self.w2, self.h2, 0);
        self.dispatch_state_warp(device, cmd, 0, h2_off, 0, self.lay.st2, 8, self.w2, self.h2, self.w2, self.h2, 0, 1);

        // === Stage L1 Workspace inside `self.lay.work` ===
        let cat_l1 = self.lay.work;
        let w1_0 = cat_l1;
        let w1_1 = cat_l1 + 48 * p1;
        let st1_up = cat_l1 + 96 * p1;
        let d1_off = cat_l1 + 104 * p1;
        let h1_off = d1_off + 64 * p1;

        self.dispatch_state_warp(device, cmd, 1, self.lay.st2, 0, st1_up, 8, self.w2, self.h2, self.w1, self.h1, 0, 8);
        self.dispatch_state_warp(device, cmd, 2, self.lay.f1[prev_bank], st1_up, w1_0, 48, self.w1, self.h1, self.w1, self.h1, 0, 48);
        self.dispatch_state_warp(device, cmd, 2, self.lay.f1[curr_bank], st1_up, w1_1, 48, self.w1, self.h1, self.w1, self.h1, 2, 48);

        self.dispatch_pw(device, cmd, self.weights.dec_l1_in, cat_l1, d1_off, 104, 64, self.w1, self.h1, 1);
        for b in self.weights.dec_l1_b {
            self.dispatch_ds(device, cmd, b, d1_off, 64, self.w1, self.h1);
        }
        self.dispatch_pw(device, cmd, self.weights.dec_l1_head, d1_off, h1_off, 64, 8, self.w1, self.h1, 0);
        self.dispatch_state_warp(device, cmd, 3, h1_off, st1_up, self.lay.st1, 8, self.w1, self.h1, self.w1, self.h1, 0, 1);

        // === Stage L0 Workspace (`cat_l0` in `work`, `d0` in `lay.d0`, `h0` in `lay.tmp`) ===
        let cat_l0 = self.lay.work;
        let w0_0 = cat_l0;
        let w0_1 = cat_l0 + 24 * p0;
        let st0_up = cat_l0 + 48 * p0;

        self.dispatch_state_warp(device, cmd, 1, self.lay.st1, 0, st0_up, 8, self.w1, self.h1, self.w0, self.h0, 0, 8);
        self.dispatch_state_warp(device, cmd, 2, self.lay.f0[prev_bank], st0_up, w0_0, 24, self.w0, self.h0, self.w0, self.h0, 0, 24);
        self.dispatch_state_warp(device, cmd, 2, self.lay.f0[curr_bank], st0_up, w0_1, 24, self.w0, self.h0, self.w0, self.h0, 2, 24);

        self.dispatch_pw(device, cmd, self.weights.dec_l0_in, cat_l0, self.lay.d0, 56, 32, self.w0, self.h0, 1);
        for b in self.weights.dec_l0_b {
            self.dispatch_ds(device, cmd, b, self.lay.d0, 32, self.w0, self.h0);
        }
        self.dispatch_pw(device, cmd, self.weights.dec_l0_head, self.lay.d0, self.lay.tmp, 32, 8, self.w0, self.h0, 0);

        // Transition out_flow + out_res -> GENERAL, run vfi_head_out, then -> SHADER_READ_ONLY_OPTIMAL
        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_gen = |img: vk::Image| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img)
                .subresource_range(sub)
        };
        let to_ro = |img: vk::Image| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img)
                .subresource_range(sub)
        };
        let ds_ho = self.ds_head_out[if prev_bank == 0 { 0 } else { 1 }];
        let pc_ho = [self.lay.tmp, st0_up, self.w0, self.h0, 0, 0];

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_gen(self.out_flow.image), to_gen(self.out_res.image)],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_head_out);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_head_out, 0, &[ds_ho], &[]);
            device.cmd_push_constants(cmd, self.pl_head_out, vk::ShaderStageFlags::COMPUTE, 0, u32_bytes(&pc_ho));
            device.cmd_dispatch(cmd, div_ceil(self.w0, 8), div_ceil(self.h0, 8), 1);

            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_ro(self.out_flow.image), to_ro(self.out_res.image)],
            );
        }
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_pipeline(self.pipe_head_out, None);
            device.destroy_pipeline(self.pipe_state_warp, None);
            device.destroy_pipeline(self.pipe_attn_app, None);
            device.destroy_pipeline(self.pipe_attn_red, None);
            device.destroy_pipeline(self.pipe_pw1x1, None);
            device.destroy_pipeline(self.pipe_dw3x3, None);
            device.destroy_pipeline(self.pipe_conv3x3, None);
            device.destroy_pipeline(self.pipe_img_in, None);
            device.destroy_pipeline_layout(self.pl_head_out, None);
            device.destroy_pipeline_layout(self.pl_img_in, None);
            device.destroy_pipeline_layout(self.pl_ssbo, None);
            device.destroy_descriptor_set_layout(self.dsl_head_out, None);
            device.destroy_descriptor_set_layout(self.dsl_img_in, None);
            device.destroy_descriptor_set_layout(self.dsl_ssbo, None);
            device.destroy_buffer(self.arena_buf, None);
            device.free_memory(self.arena_mem, None);
            device.destroy_buffer(self.weights_buf, None);
            device.free_memory(self.weights_mem, None);
        }
        destroy_img_target(device, &self.out_res);
        destroy_img_target(device, &self.out_flow);
        destroy_img_target(device, &self.rgb[1]);
        destroy_img_target(device, &self.rgb[0]);
    }
}
