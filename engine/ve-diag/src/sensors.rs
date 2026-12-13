use crate::klog::{self, KLevel};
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
    pub priv_dirty_mb: f32,
    pub pss_mb: f32,
    pub rss_mb: f32,
    pub swap_mb: f32,
    pub proc_cpu_pct: f32,
    pub threads: u32,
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
        let Ok(raw) = fs::read_to_string(&tpath) else {
            continue;
        };
        let Ok(v) = raw.trim().parse::<i64>() else {
            continue;
        };
        let c = if v > 1000 { v as f32 / 1000.0 } else { v as f32 };
        if !(15.0..=95.0).contains(&c) {
            continue;
        }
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
    if fallback.is_some() {
        return fallback;
    }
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
    let Some(path) = TEMP_PATH.get_or_init(discover_temp_path) else {
        return 0.0;
    };
    let Ok(raw) = fs::read_to_string(path) else {
        return 0.0;
    };
    let Ok(v) = raw.trim().parse::<i64>() else {
        return 0.0;
    };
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
    let Ok(s) = fs::read_to_string("/proc/self/stat") else {
        return (0, 0, 0, 0);
    };
    let Some(rp) = s.rfind(')') else {
        return (0, 0, 0, 0);
    };
    let fields: Vec<&str> = s[rp + 1..].split_whitespace().collect();
    if fields.len() <= 17 {
        return (0, 0, 0, 0);
    }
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

struct SmapsCache {
    priv_dirty_mb: f32,
    pss_mb: f32,
    swap_mb: f32,
    last_rss_mb: f32,
    tick: u32,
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
    let proc_cpu_pct = if prev_ticks > 0 && cur_jiffies >= prev_jiffies {
        let dt_sec = ticks_to_ns(now_ticks.saturating_sub(prev_ticks)) as f64 / 1e9;
        let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        if dt_sec > 0.1 {
            (((cur_jiffies - prev_jiffies) as f64 / clk_tck) / dt_sec * 100.0).clamp(0.0, 800.0) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Lock-free /proc/self/statm every tick; only walk /proc/self/smaps_rollup (mmap_lock)
    // when RSS shifts >= 3MB or every 8th tick -> eliminates periodic 1-second VSync drops!
    let rss_mb = read_rss_mb();
    if sc.tick == 0 || (rss_mb - sc.last_rss_mb).abs() >= 3.0 || sc.tick % 8 == 0 {
        let (pd, pss, sw) = read_smaps_footprint();
        sc.priv_dirty_mb = pd;
        sc.pss_mb = pss;
        sc.swap_mb = sw;
        sc.last_rss_mb = rss_mb;
    }
    sc.tick = sc.tick.wrapping_add(1);

    HardwareSensors {
        little_mhz: read_cur_mhz(little_core),
        big_mhz: read_cur_mhz(big_core),
        temp_c: read_temp_c(),
        gpu_busy_pct: read_gpu_busy(),
        priv_dirty_mb: if sc.priv_dirty_mb > 0.1 { sc.priv_dirty_mb } else { rss_mb },
        pss_mb: sc.pss_mb,
        rss_mb,
        swap_mb: sc.swap_mb,
        proc_cpu_pct,
        threads,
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
                tick: 0,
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
