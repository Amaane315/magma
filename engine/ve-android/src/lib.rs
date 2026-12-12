use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JObject, JString};
use jni::EnvUnowned;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use ve_diag::{FpsMonitor, KLevel, klog};
use ve_hal::cpu::{CoreTier, CpuTopology};
use ve_sched::PersistentWorkerPool;
use ve_vulkan::ui::{EngineMode, TimelineState};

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
static TIMELINE: OnceLock<Arc<TimelineState>> = OnceLock::new();
static RUNTIME: OnceLock<Mutex<Option<EngineRuntime>>> = OnceLock::new();

fn fps_mon() -> &'static Arc<FpsMonitor> {
    FPS_MON.get_or_init(|| Arc::new(FpsMonitor::new()))
}

fn timeline() -> &'static Arc<TimelineState> {
    TIMELINE.get_or_init(|| Arc::new(TimelineState::new()))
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

            klog::log(KLevel::Info, "BOOT", "Tensomic Magma M2.5 Studio Booting...");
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
            klog::log(
                KLevel::Info,
                "SCHED",
                &format!(
                    "All{} Speedup={:.2}x (1x={:.2}ms All={:.2}ms Skew={:.2}ms)",
                    sched.per_core.len(),
                    sched.speedup,
                    sched.single_big_ns as f64 / 1e6,
                    sched.all_core_wall_ns as f64 / 1e6,
                    sched.skew_ns as f64 / 1e6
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
                "CRASH RECOVERED"
            } else {
                "MAGMA STUDIO READY"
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
    let (big_core, little_core) = TOPO
        .get()
        .map(|t| {
            let lit = t
                .cores
                .iter()
                .find(|c| c.tier == CoreTier::Little)
                .map(|c| c.id)
                .unwrap_or(0);
            (t.fastest_core_id, lit)
        })
        .unwrap_or((0, 0));

    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop);
    let fps = Arc::clone(fps_mon());
    let tl = Arc::clone(timeline());

    let handle = std::thread::spawn(move || {
        let ptr = win_addr as *mut c_void;
        if let Err(e) = ve_vulkan::renderer::run_m2_loop(
            ptr,
            w,
            h,
            big_core,
            little_core,
            stop_clone,
            fps,
            tl,
        ) {
            klog::log(KLevel::Err, "VULKAN", &format!("Studio loop fatal exit: {e}"));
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
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeOnTouch<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    action: i32,
    x: f32,
    y: f32,
    x2: f32,
    y2: f32,
    pointer_count: i32,
) {
    timeline().on_touch(action, x, y, x2, y2, pointer_count);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeSetEngineMode<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    mode: i32,
) {
    let m = if mode == 1 {
        EngineMode::IdleShell
    } else {
        EngineMode::LiveTimeline
    };
    timeline().set_mode(m);
    let label = if m == EngineMode::IdleShell {
        "ENGINE 1: IDLE SHELL (0-FPS event-driven)"
    } else {
        "ENGINE 2: LIVE TIMELINE (VSync 60Hz)"
    };
    klog::log(KLevel::Info, "MODE", label);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeEditorAction<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    action_id: i32,
    value: f32,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let res = timeline().editor_action(action_id, value);
            JString::from_str(env, &res)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeImportVideoFd<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    fd: i32,
    name: JString<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let clip_name = name.try_to_string(env)?;
            let out = match ve_vulkan::mp4_probe::probe_mp4_fd(fd) {
                Ok(info) => {
                    let mode_tag = if info.needs_proxy {
                        "PROXY_720P_GOP15"
                    } else {
                        "DIRECT_ZERO_COPY"
                    };
                    klog::log(
                        KLevel::Info,
                        "MP4",
                        &format!(
                            "'{}' {:.1}MB | {}x{} {:.1}fps dur={:.2}s frames={} kf={} gop={} -> {}",
                            clip_name,
                            info.file_size_bytes as f64 / (1024.0 * 1024.0),
                            info.width,
                            info.height,
                            info.fps,
                            info.duration_sec,
                            info.total_frames,
                            info.keyframes,
                            info.avg_gop,
                            mode_tag
                        ),
                    );
                    timeline().add_imported_clip(&clip_name, info.duration_sec, info.width, info.height)
                }
                Err(e) => {
                    klog::log(KLevel::Warn, "MP4", &format!("Probe '{}' failed: {e}", clip_name));
                    format!("Import probe error: {e}")
                }
            };
            JString::from_str(env, &out)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeGetStatusBar<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let s = format!(
                "{}  |  {}",
                timeline().format_status_bar(),
                fps_mon().format_compact_pill()
            );
            JString::from_str(env, &s)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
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
            let s = klog::format_console(lvl, 128);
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

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_amaane_magma_MainActivity_nativeDumpDiagnostics<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    cache_dir: JString<'local>,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> jni::errors::Result<JString<'local>> {
            let dir = cache_dir.try_to_string(env)?;
            let dump = format!(
                "{}\n--- MAGMA KERNEL v2 CONSOLE ---\n{}",
                fps_mon().format_hud(),
                klog::format_console(KLevel::Info, 128)
            );
            let out_path = PathBuf::from(&dir).join("magma_diag.log");
            let _ = fs::write(&out_path, &dump);
            klog::log(KLevel::Info, "DUMP", &format!("Saved diag -> {}", out_path.display()));
            JString::from_str(env, &dump)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}
