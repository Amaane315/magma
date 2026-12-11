use std::ffi::{CStr, c_char, c_void};

#[derive(Debug, Clone)]
pub struct AndroidApiCaps {
    pub sdk_int: u32,
    pub has_adpf: bool,
    pub has_thermal: bool,
    pub has_mediandk: bool,
    pub has_aaudio: bool,
}

unsafe extern "C" {
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> i32;
}

fn read_sdk_int() -> u32 {
    let mut buf = [0u8; 92];
    let len = unsafe {
        __system_property_get(
            c"ro.build.version.sdk".as_ptr(),
            buf.as_mut_ptr() as *mut c_char,
        )
    };
    if len <= 0 {
        return 0;
    }
    let slice = &buf[..(len as usize).min(buf.len())];
    core::str::from_utf8(slice)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

fn probe_sym(lib: &CStr, sym: &CStr) -> bool {
    unsafe {
        let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_LAZY);
        if handle.is_null() {
            return false;
        }
        let ptr: *mut c_void = libc::dlsym(handle, sym.as_ptr());
        let found = !ptr.is_null();
        libc::dlclose(handle);
        found
    }
}

pub fn probe_android_api() -> AndroidApiCaps {
    AndroidApiCaps {
        sdk_int: read_sdk_int(),
        has_adpf: probe_sym(c"libandroid.so", c"APerformanceHint_getManager"),
        has_thermal: probe_sym(c"libandroid.so", c"AThermal_acquireManager"),
        has_mediandk: probe_sym(c"libmediandk.so", c"AMediaCodec_createDecoderByType"),
        has_aaudio: probe_sym(c"libaaudio.so", c"AAudio_createStreamBuilder"),
    }
}
