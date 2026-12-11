use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JObject, JString};
use jni::EnvUnowned;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use ve_diag::{FpsMonitor, KLevel, klog};
use ve_hal::cpu::CpuTopology;
use ve_sched::PersistentWorkerPool;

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

static TOPO: OnceLock<CpuTopology> = OnceLock::new();
static WORKER_POOL: OnceLock<Arc<PersistentWorkerPool>> = OnceLock::new();
static FPS_MON: OnceLock<Arc<FpsMonitor>> = OnceLock::new();
static RUNTIME: OnceLock<Mutex<Option<EngineRuntime>>> = OnceLock::new();

fn fps_mon() -> &'static Arc<FpsMonitor> {
    FPS_MON.get_or_init(|| Arc::new(FpsMonitor::new()))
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
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeInitEngine<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    cache_dir: JString<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            klog::init_boot_clock();
            let cache_path = cache_dir.try_to_string(env)?;
            let prev_crash = ve_diag::crash::install_blackbox(&cache_path);

            klog::log(KLevel::Info, "BOOT", "Tensomic Magma M1.6 Engine Booting...");
            let api = ve_hal::android_api::probe_android_api();
            klog::log(
                KLevel::Info,
                "HAL",
                &format!(
                    "Android API={} ADPF={} THRM={} VPU={} AAUDIO={}",
                    api.sdk_int, api.has_adpf, api.has_thermal, api.has_mediandk, api.has_aaudio
                ),
            );

            let cpu = TOPO.get_or_init(ve_hal::cpu::probe_cpu_topology).clone();
            for c in &cpu.cores {
                klog::log(
                    KLevel::Info,
                    "CPU",
                    &format!(
                        "C{} {:?} {}MHz NEON={:.2}ms S={:.2} W={:.1}%",
                        c.id,
                        c.tier,
                        c.max_freq_khz / 1000,
                        c.bench_ns as f64 / 1e6,
                        c.score,
                        c.work_share * 100.0
                    ),
                );
            }

            let mem = ve_mem::run_m1_mem_benchmark(&cache_path);
            let mem_lvl = if mem.tlsf_leaked_bytes == 0 && mem.cold_tmp_status.starts_with("OK") {
                KLevel::Info
            } else {
                KLevel::Err
            };
            klog::log(
                mem_lvl,
                "MEM",
                &format!(
                    "RAM={}/{}MB Cap={}MB | TLSF=~{}ns/op Leaks={}B | Tmp={}",
                    mem.ram.avail_mb,
                    mem.ram.total_mb,
                    mem.ram.engine_cap_mb,
                    mem.tlsf_avg_ns,
                    mem.tlsf_leaked_bytes,
                    mem.cold_tmp_status
                ),
            );

            let pool = WORKER_POOL.get_or_init(|| Arc::new(PersistentWorkerPool::spawn(&cpu)));
            let sched = pool.run_work_stealing_stress();
            let skew_ms = sched.skew_ns as f64 / 1e6;
            let sched_lvl = if skew_ms > 1.0 { KLevel::Warn } else { KLevel::Info };
            klog::log(
                sched_lvl,
                "SCHED",
                &format!(
                    "PersistentPool(ADPF={}) 1xBig={:.2}ms All{}={:.2}ms Speedup={:.2}x Skew={:.2}ms",
                    sched.adpf_workers,
                    sched.single_big_ns as f64 / 1e6,
                    sched.per_core.len(),
                    sched.all_core_wall_ns as f64 / 1e6,
                    sched.speedup,
                    skew_ms
                ),
            );

            match ve_vulkan::probe::probe_vulkan() {
                Ok(v) => {
                    klog::log(
                        KLevel::Info,
                        "GPU",
                        &format!(
                            "{} v{} Heap={}MB Subg={} FP16={} AHB={} YCbCr={} DispTm={}",
                            v.device_name,
                            v.api_version,
                            v.total_device_local_mb,
                            v.subgroup_size,
                            v.has_fp16,
                            v.has_ahb_ext,
                            v.has_ycbcr_ext,
                            v.has_display_timing
                        ),
                    );
                }
                Err(e) => klog::log(KLevel::Err, "GPU", &format!("Probe failed: {e}")),
            }

            let status = if prev_crash.is_some() {
                "RECOVERED PREVIOUS CRASH (check CRIT logs)"
            } else {
                "BOOT OK"
            };
            JString::from_str(env, status)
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
        klog::log(KLevel::Err, "JNI", "nativeStartVulkan received NULL surface");
        return;
    }

    let win = unsafe {
        ANativeWindow_fromSurface(
            unowned_env.as_raw() as *mut c_void,
            raw_surface as *mut c_void,
        )
    };
    if win.is_null() {
        klog::log(KLevel::Err, "JNI", "ANativeWindow_fromSurface returned NULL");
        return;
    }

    let w = unsafe { ANativeWindow_getWidth(win) }.max(1) as u32;
    let h = unsafe { ANativeWindow_getHeight(win) }.max(1) as u32;
    let win_addr = win as usize;
    let core_id = TOPO.get().map(|t| t.fastest_core_id).unwrap_or(0);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let fps = Arc::clone(fps_mon());

    let handle = std::thread::spawn(move || {
        let ptr = win_addr as *mut c_void;
        if let Err(e) = ve_vulkan::renderer::run_m1_loop(ptr, w, h, core_id, stop_clone, fps) {
            klog::log(KLevel::Err, "VULKAN", &format!("Loop fatal exit: {e}"));
        }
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
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeGetFpsHud<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let s = fps_mon().format_hud();
            JString::from_str(env, &s)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeGetKernelConsole<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    min_level: i32,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let lvl = match min_level {
                1 => KLevel::Warn,
                2 => KLevel::Err,
                3 => KLevel::Crit,
                _ => KLevel::Info,
            };
            let s = klog::format_console(lvl, 96);
            JString::from_str(env, &s)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeGetKernelSeq<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> i64 {
    klog::live_seq() as i64
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeRunStressTest<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) {
    if let Some(pool) = WORKER_POOL.get().cloned() {
        std::thread::spawn(move || {
            klog::log(KLevel::Info, "STRESS", "Dispatching 256-tile Work-Stealing NEON stress...");
            let r = pool.run_work_stealing_stress();
            let mut per = String::new();
            for c in &r.per_core {
                per.push_str(&format!(
                    "C{}:{}t/{:.2}ms ",
                    c.core_id,
                    c.tiles_done,
                    c.elapsed_ns as f64 / 1e6
                ));
            }
            let skew = r.skew_ns as f64 / 1e6;
            let lvl = if skew > 1.0 { KLevel::Warn } else { KLevel::Info };
            klog::log(
                lvl,
                "STRESS",
                &format!(
                    "Done: {:.2}x (1x={:.2}ms All={:.2}ms Skew={:.2}ms) | {per}",
                    r.speedup,
                    r.single_big_ns as f64 / 1e6,
                    r.all_core_wall_ns as f64 / 1e6,
                    skew
                ),
            );
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeClearConsole<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) {
    klog::clear();
    klog::log(KLevel::Info, "KLOG", "Kernel console ring cleared by user");
}
