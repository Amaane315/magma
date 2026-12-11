use ash::vk;
use std::ffi::CStr;

#[derive(Debug, Clone)]
pub struct VulkanProbeReport {
    pub device_name: String,
    pub api_version: String,
    pub subgroup_size: u32,
    pub has_fp16: bool,
    pub has_lazy_tile_mem: bool,
    pub has_ahb_ext: bool,
    pub has_ycbcr_ext: bool,
    pub has_mem_budget_ext: bool,
    pub has_display_timing: bool,
    pub has_async_compute: bool,
    pub total_device_local_mb: u64,
}

pub fn probe_vulkan() -> Result<VulkanProbeReport, String> {
    let entry = unsafe {
        ash::Entry::load().map_err(|e| format!("libvulkan.so load failed: {e}"))?
    };

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"Magma")
        .engine_name(c"Tensomic-Magma")
        .api_version(vk::API_VERSION_1_1);

    let instance_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe {
        entry
            .create_instance(&instance_ci, None)
            .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?
    };

    let pdevices = unsafe {
        instance
            .enumerate_physical_devices()
            .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?
    };
    let pdevice = *pdevices.first().ok_or("No Vulkan physical device found")?;

    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let props = {
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        unsafe { instance.get_physical_device_properties2(pdevice, &mut props2) };
        props2.properties
    };
    let subgroup_size = subgroup.subgroup_size;

    let device_name = unsafe {
        CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    let api_version = format!(
        "{}.{}.{}",
        vk::api_version_major(props.api_version),
        vk::api_version_minor(props.api_version),
        vk::api_version_patch(props.api_version)
    );

    let mut fp16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    {
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fp16_feat);
        unsafe { instance.get_physical_device_features2(pdevice, &mut feats2) };
    }
    let has_fp16 = fp16_feat.shader_float16 == vk::TRUE;

    let exts = unsafe {
        instance
            .enumerate_device_extension_properties(pdevice)
            .unwrap_or_default()
    };
    let has_ext = |target: &str| -> bool {
        exts.iter().any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy();
            name == target
        })
    };

    let has_ahb_ext = has_ext("VK_ANDROID_external_memory_android_hardware_buffer");
    let has_ycbcr_ext = has_ext("VK_KHR_sampler_ycbcr_conversion")
        || props.api_version >= vk::API_VERSION_1_1;
    let has_mem_budget_ext = has_ext("VK_EXT_memory_budget");
    let has_display_timing = has_ext("VK_GOOGLE_display_timing");

    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };
    let has_lazy_tile_mem = mem_props.memory_types[..mem_props.memory_type_count as usize]
        .iter()
        .any(|mt| mt.property_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED));

    let total_device_local_mb = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size / (1024 * 1024))
        .sum();

    let queues = unsafe { instance.get_physical_device_queue_family_properties(pdevice) };
    let has_async_compute = queues.iter().any(|q| {
        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    });

    unsafe { instance.destroy_instance(None) };

    Ok(VulkanProbeReport {
        device_name,
        api_version,
        subgroup_size,
        has_fp16,
        has_lazy_tile_mem,
        has_ahb_ext,
        has_ycbcr_ext,
        has_mem_budget_ext,
        has_display_timing,
        has_async_compute,
        total_device_local_mb,
    })
}

pub fn format_vulkan_report(r: &VulkanProbeReport) -> String {
    format!(
        "=== VULKAN GPU SILICON ===\n\
         GPU: {} (Vulkan {})\n\
         DeviceLocal Heap: {} MB | Subgroup: {} | FP16 ALU: {}\n\
         TBDR Lazy Tile SRAM: {} | Async Compute Queue: {}\n\
         AHardwareBuffer Ext: {} | YCbCr Conv: {}\n\
         MemoryBudget Ext: {} | GoogleDisplayTiming: {}\n",
        r.device_name,
        r.api_version,
        r.total_device_local_mb,
        r.subgroup_size,
        r.has_fp16,
        r.has_lazy_tile_mem,
        r.has_async_compute,
        r.has_ahb_ext,
        r.has_ycbcr_ext,
        r.has_mem_budget_ext,
        r.has_display_timing
    )
}
