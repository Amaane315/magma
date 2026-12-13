use crate::timer::{read_ticks, ticks_to_ns};
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreTier {
    Big,
    Mid,
    Little,
}

#[derive(Debug, Clone)]
pub struct CoreInfo {
    pub id: usize,
    pub max_freq_khz: u64,
    pub bench_ns: u64,
    pub score: f64,
    pub work_share: f64,
    pub tier: CoreTier,
}

#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub cores: Vec<CoreInfo>,
    pub fastest_core_id: usize,
    pub big_mask: u64,
    pub little_mask: u64,
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
pub fn bench_neon_fma(iterations: u64) -> f32 {
    if iterations == 0 {
        return 0.0;
    }
    let res_bits: u32;
    unsafe {
        core::arch::asm!(
            "dup v0.4s, {one:w}",
            "dup v1.4s, {a:w}",
            "dup v2.4s, {b:w}",
            "mov v3.16b, v0.16b",
            "mov v4.16b, v0.16b",
            "mov v5.16b, v0.16b",
            "2:",
            "fmla v0.4s, v1.4s, v2.4s",
            "fmla v3.4s, v1.4s, v2.4s",
            "fmla v4.4s, v1.4s, v2.4s",
            "fmla v5.4s, v1.4s, v2.4s",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "fadd v0.4s, v0.4s, v3.4s",
            "fadd v4.4s, v4.4s, v5.4s",
            "fadd v0.4s, v0.4s, v4.4s",
            "fmov {out:w}, s0",
            cnt = inout(reg) iterations => _,
            one = in(reg) 1.0f32.to_bits(),
            a = in(reg) 1.000001f32.to_bits(),
            b = in(reg) 0.999999f32.to_bits(),
            out = lateout(reg) res_bits,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            options(nomem, nostack),
        );
    }
    f32::from_bits(res_bits)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn bench_neon_fma(_iterations: u64) -> f32 {
    1.0
}

pub fn pin_current_thread(core_id: usize) -> bool {
    if core_id >= libc::CPU_SETSIZE as usize {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_id, &mut set);
        libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

pub fn unpin_current_thread_all_cores() -> bool {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }
        .clamp(1, libc::CPU_SETSIZE as libc::c_long) as usize;
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for id in 0..n {
            libc::CPU_SET(id, &mut set);
        }
        libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

pub fn pin_current_thread_cores(cores: &[usize]) -> bool {
    if cores.is_empty() {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let mut added = 0usize;
        for &c in cores {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
                added += 1;
            }
        }
        if added == 0 {
            return false;
        }
        libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

/// Pin Vulkan render thread to the Big CPU cluster (e.g. C6+C7 on 8-core SoCs)
/// so a single-core preemption never stalls VSync.
pub fn pin_big_cluster(fastest_core_id: usize) -> bool {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
    if n >= 6 && fastest_core_id >= 1 {
        pin_current_thread_cores(&[fastest_core_id - 1, fastest_core_id])
    } else {
        pin_current_thread(fastest_core_id)
    }
}

/// Pin background HW-VPU / AAudio / Sensor threads to LITTLE cores (C0..C5 on 8-core SoCs)
/// so they NEVER preempt the Vulkan render thread on Big cores!
pub fn pin_little_cluster() -> bool {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
    if n >= 6 {
        let lit_end = n - 2;
        let mut cores = [0usize; 8];
        let cnt = lit_end.min(8);
        for (i, slot) in cores[..cnt].iter_mut().enumerate() {
            *slot = i;
        }
        pin_current_thread_cores(&cores[..cnt])
    } else {
        unpin_current_thread_all_cores()
    }
}

fn read_max_freq_khz(core_id: usize) -> u64 {
    let path = format!("/sys/devices/system/cpu/cpu{core_id}/cpufreq/cpuinfo_max_freq");
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

pub fn probe_cpu_topology() -> CpuTopology {
    let num_cores = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
    let mut raw: Vec<(usize, u64, u64)> = Vec::with_capacity(num_cores);

    let handle = std::thread::spawn(move || {
        let mut results = Vec::with_capacity(num_cores);
        for core_id in 0..num_cores {
            let max_khz = read_max_freq_khz(core_id);
            let _ = pin_current_thread(core_id);
            // Warmup DVFS governor
            let _ = core::hint::black_box(bench_neon_fma(60_000));

            let mut best_ns = u64::MAX;
            for _ in 0..5 {
                let t0 = read_ticks();
                let _ = core::hint::black_box(bench_neon_fma(200_000));
                let t1 = read_ticks();
                let ns = ticks_to_ns(t1.saturating_sub(t0)).max(1);
                if ns < best_ns {
                    best_ns = ns;
                }
            }
            results.push((core_id, max_khz, best_ns));
        }
        results
    });

    if let Ok(r) = handle.join() {
        raw = r;
    }

    let min_ns = raw.iter().map(|x| x.2).min().unwrap_or(1) as f64;
    let mut cores: Vec<CoreInfo> = raw
        .into_iter()
        .map(|(id, max_freq_khz, bench_ns)| {
            let score = (min_ns / (bench_ns as f64)).clamp(0.05, 1.0);
            let tier = if score >= 0.80 {
                CoreTier::Big
            } else if score >= 0.55 {
                CoreTier::Mid
            } else {
                CoreTier::Little
            };
            CoreInfo {
                id,
                max_freq_khz,
                bench_ns,
                score,
                work_share: 0.0,
                tier,
            }
        })
        .collect();

    let total_score: f64 = cores.iter().map(|c| c.score).sum::<f64>().max(0.001);
    let mut fastest_core_id = 0usize;
    let mut best_score = 0.0f64;
    let mut big_mask = 0u64;
    let mut little_mask = 0u64;

    for c in &mut cores {
        c.work_share = c.score / total_score;
        if c.score > best_score {
            best_score = c.score;
            fastest_core_id = c.id;
        }
        if c.id < 64 {
            match c.tier {
                CoreTier::Big | CoreTier::Mid => big_mask |= 1u64 << c.id,
                CoreTier::Little => little_mask |= 1u64 << c.id,
            }
        }
    }

    CpuTopology {
        cores,
        fastest_core_id,
        big_mask,
        little_mask,
    }
}
