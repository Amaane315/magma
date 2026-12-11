use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JObject, JString};
use jni::EnvUnowned;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use ve_vulkan::renderer::TelemetryShared;

#[link(name = "android")]
unsafe extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
    fn ANativeWindow_getWidth(window: *mut c_void) -> i32;
    fn ANativeWindow_getHeight(window: *mut c_void) -> i32;
}

struct EngineRuntime {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

static FASTEST_CORE: OnceLock<usize> = OnceLock::new();
static TELEMETRY: OnceLock<Arc<TelemetryShared>> = OnceLock::new();
static RUNTIME: OnceLock<Mutex<Option<EngineRuntime>>> = OnceLock::new();

fn telemetry() -> &'static Arc<TelemetryShared> {
    TELEMETRY.get_or_init(|| Arc::new(TelemetryShared::new()))
}

fn runtime() -> &'static Mutex<Option<EngineRuntime>> {
    RUNTIME.get_or_init(|| Mutex::new(None))
}

fn stop_internal() {
    if let Ok(mut guard) = runtime().lock() {
        if let Some(mut rt) = guard.take() {
            rt.stop.store(true, Ordering::Relaxed);
            if let Some(h) = rt.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeInitM1<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    cache_dir: JString<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let cache_path = cache_dir.try_to_string(env)?;
            let api = ve_hal::android_api::probe_android_api();
            let cpu = ve_hal::cpu::probe_cpu_topology();
            let _ = FASTEST_CORE.set(cpu.fastest_core_id);

            let mem = ve_mem::run_m1_mem_benchmark(&cache_path);
            let sched = ve_sched::run_all_core_weighted_stress(&cpu);

            let mut report = ve_hal::format_cpu_report(&cpu, &api);
            report.push('\n');
            report.push_str(&ve_mem::format_mem_report(&mem));
            report.push('\n');
            report.push_str(&ve_sched::format_sched_report(&sched));
            report.push('\n');

            match ve_vulkan::probe::probe_vulkan() {
                Ok(vk_rep) => report.push_str(&ve_vulkan::probe::format_vulkan_report(&vk_rep)),
                Err(e) => report.push_str(&format!("=== VULKAN PROBE ERROR ===\n{e}\n")),
            }

            JString::from_str(env, &report)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeStartVulkan<'local>(
    unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    surface: JObject<'local>,
) {
    stop_internal();

    let raw_surface = surface.as_raw();
    if raw_surface.is_null() {
        return;
    }

    let win = unsafe {
        ANativeWindow_fromSurface(
            unowned_env.as_raw() as *mut c_void,
            raw_surface as *mut c_void,
        )
    };
    if win.is_null() {
        return;
    }

    let w = unsafe { ANativeWindow_getWidth(win) }.max(1) as u32;
    let h = unsafe { ANativeWindow_getHeight(win) }.max(1) as u32;
    let win_addr = win as usize;
    let core_id = *FASTEST_CORE.get().unwrap_or(&0);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let tel = Arc::clone(telemetry());

    let handle = std::thread::spawn(move || {
        let ptr = win_addr as *mut c_void;
        let _ = ve_vulkan::renderer::run_m0_loop(ptr, w, h, core_id, stop_clone, tel);
        unsafe { ANativeWindow_release(ptr) };
    });

    if let Ok(mut guard) = runtime().lock() {
        *guard = Some(EngineRuntime {
            stop,
            handle: Some(handle),
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeStopVulkan<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) {
    stop_internal();
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeGetTelemetry<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let t = telemetry();
            let frames = t.frame_count.load(Ordering::Relaxed);
            let ns = t.last_frame_ns.load(Ordering::Relaxed);
            let core = t.pinned_core.load(Ordering::Relaxed);
            let ms = ns as f64 / 1_000_000.0;
            let fps = if ns > 0 { 1_000_000_000.0 / ns as f64 } else { 0.0 };
            let s = format!(
                "MAGMA LIVE VULKAN [C{core}] | Frames: {frames} | Frame: {ms:.2}ms (~{fps:.1} Hz)"
            );
            JString::from_str(env, &s)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}
