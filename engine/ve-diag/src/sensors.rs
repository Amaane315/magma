use crate::flight_disk;
use crate::klog::{self, KLevel};
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use ve_hal::timer::{read_ticks, ticks_to_ns};

#[derive(Clone, Copy, Default)]
pub struct HardwareSensors {
    pub little_mhz: u32,
    pub big_mhz: u32,
    pub temp_c: f32,
    pub gpu_busy_pct: i32,
    pub gpu_mhz: u32,
    pub priv_dirty_mb: f32,
    pub pss_mb: f32,
    pub rss_mb: f32,
    pub swap_mb: f32,
    pub proc_cpu_pct: f32,
    pub threads: u32,
    pub open_fds: u32,
    pub maj_faults: u64,
    pub min_faults: u64,
}

static TEMP_PATH: OnceLock<Option<String>> = OnceLock::new();
static LAST_MAJFLT: AtomicU64 = AtomicU64::new(0);
static LAST_PROC_JIFFIES: AtomicU64 = AtomicU64::new(0);
static LAST_SAMPLE_TICKS: AtomicU64 = AtomicU64::new(0);
static CORE_LIT: AtomicUsize = AtomicUsize::new(0);
static CORE_BIG: AtomicUsize = AtomicUsize::new(6);
static CACHED: OnceLock<Mutex<HardwareSensors>> = OnceLock::new();

fn discover_temp_path() -> Option<String> {
    let mut fallback: Option<String> = None;
    for i in 0..48 {
        let tpath = format!("/sys/class/thermal/thermal_zone{i}/temp");
        let Ok(raw) = fs::read_to_string(&tpath) else { continue; };
        let Ok(v) = raw.trim().parse::<i64>() else { continue; };
        let c = if v > 1000 { v as f32 / 1000.0 } else { v as f32 };
        if !(15.0..=95.0).contains(&c) { continue; }
        let kind = fs::read_to_string(format!("/sys/class/thermal/thermal_zone{i}/type"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if kind.contains("cpu") || kind.contains("soc") || kind.contains("tsens") || kind.contains("gpu") {
            return Some(tpath);
        }
        if fallback.is_none() {
            fallback = Some(tpath);
        }
    }
    if fallback.is_some() { return fallback; }
    let batt = "/sys/class/power_supply/battery/temp";
    if fs::read_to_string(batt).is_ok() {
        return Some(batt.to_string());
    }
    None
}

fn read_cur_mhz(core_id: usize) -> u32 {
    let p = format!("/sys/devices/system/cpu/cpu{core_id}/cpufreq/scaling_cur_freq");
    fs::read_to_string(p)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|khz| khz / 1000)
        .unwrap_or(0)
}

fn read_temp_c() -> f32 {
    let Some(path) = TEMP_PATH.get_or_init(discover_temp_path) else { return 0.0; };
    let Ok(raw) = fs::read_to_string(path) else { return 0.0; };
    let Ok(v) = raw.trim().parse::<i64>() else { return 0.0; };
    if path.contains("battery") {
        v as f32 / 10.0
    } else if v > 1000 {
        v as f32 / 1000.0
    } else {
        v as f32
    }
}

fn read_gpu_busy() -> i32 {
    if let Ok(s) = fs::read_to_string("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage") {
        let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = digits.parse::<i32>() {
            return v.clamp(0, 100);
        }
    }
    -1
}

fn read_gpu_mhz() -> u32 {
    if let Ok(s) = fs::read_to_string("/sys/class/kgsl/kgsl-3d0/clock_mhz") {
        if let Ok(v) = s.trim().parse::<u32>() { return v; }
    }
    if let Ok(s) = fs::read_to_string("/sys/class/kgsl/kgsl-3d0/gpuclk") {
        if let Ok(hz) = s.trim().parse::<u64>() { return (hz / 1_000_000) as u32; }
    }
    0
}

fn read_open_fds() -> u32 {
    fs::read_dir("/proc/self/fd")
        .map(|rd| rd.count().saturating_sub(1) as u32)
        .unwrap_or(0)
}

fn read_smaps_footprint() -> (f32, f32, f32) {
    let Ok(s) = fs::read_to_string("/proc/self/smaps_rollup") else {
        return (0.0, 0.0, 0.0);
    };
    let mut pss_kb = 0u64;
    let mut priv_dirty_kb = 0u64;
    let mut swap_kb = 0u64;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("Pss:") {
            pss_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Private_Dirty:") {
            priv_dirty_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("SwapPss:") {
            swap_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
    }
    (
        (priv_dirty_kb + swap_kb) as f32 / 1024.0,
        pss_kb as f32 / 1024.0,
        swap_kb as f32 / 1024.0,
    )
}

fn read_proc_stat() -> (u32, u64, u64, u64) {
    let Ok(s) = fs::read_to_string("/proc/self/stat") else { return (0, 0, 0, 0); };
    let Some(rp) = s.rfind(')') else { return (0, 0, 0, 0); };
    let fields: Vec<&str> = s[rp + 1..].split_whitespace().collect();
    if fields.len() <= 17 { return (0, 0, 0, 0); }
    let minflt = fields[7].parse::<u64>().unwrap_or(0);
    let majflt = fields[9].parse::<u64>().unwrap_or(0);
    let utime = fields[11].parse::<u64>().unwrap_or(0);
    let stime = fields[12].parse::<u64>().unwrap_or(0);
    let threads = fields[17].parse::<u32>().unwrap_or(0);
    (threads, majflt, minflt, utime + stime)
}

fn read_rss_mb() -> f32 {
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    if let Ok(s) = fs::read_to_string("/proc/self/statm") {
        if let Some(rss_pages) = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()) {
            return (rss_pages * page_sz) as f32 / (1024.0 * 1024.0);
        }
    }
    0.0
}

/// Samples per-thread CPU% and exact ARM64 core ID (C0..C7) for our own process's threads!
fn sample_thread_cores(prev_map: &mut HashMap<i32, u64>, dt_sec: f64, clk_tck: f64) -> String {
    let Ok(rd) = fs::read_dir("/proc/self/task") else {
        return String::new();
    };
    let mut fresh: HashMap<i32, u64> = HashMap::with_capacity(prev_map.len().max(24));
    let mut active: Vec<(f32, String, u32)> = Vec::new();

    for entry in rd.flatten() {
        let Ok(tid) = entry.file_name().to_string_lossy().parse::<i32>() else { continue; };
        let p = entry.path().join("stat");
        let Ok(s) = fs::read_to_string(p) else { continue; };
        let Some(lp) = s.find('(') else { continue; };
        let Some(rp) = s.rfind(')') else { continue; };
        let comm = &s[lp + 1..rp];
        let fields: Vec<&str> = s[rp + 1..].split_whitespace().collect();
        if fields.len() <= 36 { continue; }
        let utime = fields[11].parse::<u64>().unwrap_or(0);
        let stime = fields[12].parse::<u64>().unwrap_or(0);
        let cpu = fields[36].parse::<u32>().unwrap_or(0);
        let tot = utime + stime;
        fresh.insert(tid, tot);

        if let Some(&old) = prev_map.get(&tid) {
            if tot > old && dt_sec > 0.1 {
                let pct = (((tot - old) as f64 / clk_tck) / dt_sec * 100.0).clamp(0.0, 100.0) as f32;
                if pct >= 1.5 || comm.starts_with("magma-") {
                    active.push((pct, comm.chars().take(10).collect(), cpu));
                }
            }
        }
    }
    *prev_map = fresh;
    active.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = String::new();
    for (pct, nm, cpu) in active.into_iter().take(8) {
        if !out.is_empty() { out.push(' '); }
        out.push_str(&format!("{nm}@C{cpu}:{pct:.0}%"));
    }
    out
}

struct SmapsCache {
    priv_dirty_mb: f32,
    pss_mb: f32,
    swap_mb: f32,
    last_rss_mb: f32,
    base_fd: u32,
    last_fd_warn: u32,
    tick: u32,
    thr_jiffies: HashMap<i32, u64>,
}

fn sample_sensors_blocking(little_core: usize, big_core: usize, sc: &mut SmapsCache) -> HardwareSensors {
    let (threads, maj_faults, min_faults, cur_jiffies) = read_proc_stat();
    let prev_maj = LAST_MAJFLT.swap(maj_faults, Ordering::Relaxed);
    if prev_maj > 0 && maj_faults > prev_maj {
        klog::log(
            KLevel::Warn,
            "PAGEFLT",
            &format!("Major page faults increased: {} -> {}", prev_maj, maj_faults),
        );
    }

    let now_ticks = read_ticks();
    let prev_ticks = LAST_SAMPLE_TICKS.swap(now_ticks, Ordering::Relaxed);
    let prev_jiffies = LAST_PROC_JIFFIES.swap(cur_jiffies, Ordering::Relaxed);
    let dt_sec = if prev_ticks > 0 {
        ticks_to_ns(now_ticks.saturating_sub(prev_ticks)) as f64 / 1e9
    } else {
        0.0
    };
    let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
    let proc_cpu_pct = if prev_ticks > 0 && cur_jiffies >= prev_jiffies && dt_sec > 0.1 {
        (((cur_jiffies - prev_jiffies) as f64 / clk_tck) / dt_sec * 100.0).clamp(0.0, 800.0) as f32
    } else {
        0.0
    };

    let rss_mb = read_rss_mb();
    if sc.tick == 0 || (rss_mb - sc.last_rss_mb).abs() >= 3.0 || sc.tick % 8 == 0 {
        let (pd, pss, sw) = read_smaps_footprint();
        sc.priv_dirty_mb = pd;
        sc.pss_mb = pss;
        sc.swap_mb = sw;
        sc.last_rss_mb = rss_mb;
    }

    let open_fds = read_open_fds();
    if sc.tick == 2 && open_fds > 0 {
        sc.base_fd = open_fds;
    }
    if sc.base_fd > 0 && open_fds > sc.base_fd + 160 && open_fds > sc.last_fd_warn + 30 {
        sc.last_fd_warn = open_fds;
        klog::log(
            KLevel::Warn,
            "FD-LEAK",
            &format!("Open FDs climbed: {} (baseline {}) — check FD leak!", open_fds, sc.base_fd),
        );
    }

    let lit_mhz = read_cur_mhz(little_core);
    let big_mhz = read_cur_mhz(big_core);
    let temp_c = read_temp_c();
    let gpu_busy = read_gpu_busy();
    let gpu_mhz = read_gpu_mhz();
    let priv_mb = if sc.priv_dirty_mb > 0.1 { sc.priv_dirty_mb } else { rss_mb };

    // Every 2 seconds write a complete [HEALTH] line with per-thread core placement directly to split disk log
    if sc.tick % 2 == 1 {
        let thr_str = sample_thread_cores(&mut sc.thr_jiffies, dt_sec.max(1.0), clk_tck);
        let us = klog::uptime_us();
        let gpu_tag = if gpu_busy >= 0 {
            format!(" GPU:{gpu_busy}%@{gpu_mhz}")
        } else {
            String::new()
        };
        let line = format!(
            "[{:>5}.{:06}] [HEALTH] Priv={:.1}MB PSS={:.1}MB RSS={:.1}MB Swp={:.1}MB FD={} THR={} | CPU={:.0}% B:{}MHz L:{}MHz{}",
            us / 1_000_000,
            us % 1_000_000,
            priv_mb,
            sc.pss_mb,
            rss_mb,
            sc.swap_mb,
            open_fds,
            threads,
            proc_cpu_pct,
            big_mhz,
            lit_mhz,
            gpu_tag
        );
        let full = if thr_str.is_empty() {
            format!("{line} T={temp_c:.1}C")
        } else {
            format!("{line} T={temp_c:.1}C | {thr_str}")
        };
        flight_disk::append_line(&full);
    }

    sc.tick = sc.tick.wrapping_add(1);

    HardwareSensors {
        little_mhz: lit_mhz,
        big_mhz,
        temp_c,
        gpu_busy_pct: gpu_busy,
        gpu_mhz,
        priv_dirty_mb: priv_mb,
        pss_mb: sc.pss_mb,
        rss_mb,
        swap_mb: sc.swap_mb,
        proc_cpu_pct,
        threads,
        open_fds,
        maj_faults,
        min_faults,
    }
}

pub fn sample_sensors(little_core: usize, big_core: usize) -> HardwareSensors {
    CORE_LIT.store(little_core, Ordering::Relaxed);
    CORE_BIG.store(big_core, Ordering::Relaxed);
    let cache = CACHED.get_or_init(|| {
        let m = Mutex::new(HardwareSensors::default());
        std::thread::spawn(|| {
            klog::set_thread_name("magma-sns");
            let _ = ve_hal::cpu::pin_little_cluster();
            let mut sc = SmapsCache {
                priv_dirty_mb: 0.0,
                pss_mb: 0.0,
                swap_mb: 0.0,
                last_rss_mb: -999.0,
                base_fd: 0,
                last_fd_warn: 0,
                tick: 0,
                thr_jiffies: HashMap::with_capacity(32),
            };
            loop {
                let lit = CORE_LIT.load(Ordering::Relaxed);
                let big = CORE_BIG.load(Ordering::Relaxed);
                let fresh = sample_sensors_blocking(lit, big, &mut sc);
                if let Some(cm) = CACHED.get() {
                    if let Ok(mut g) = cm.lock() {
                        *g = fresh;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(1000));
            }
        });
        m
    });
    cache.lock().map(|g| *g).unwrap_or_default()
}

pub fn quick_mem_fd() -> (f32, f32, u32) {
    let (foot, _pss, swap) = read_smaps_footprint();
    let priv_mb = if foot > 0.1 { foot } else { read_rss_mb() };
    (priv_mb, swap, read_open_fds())
}
