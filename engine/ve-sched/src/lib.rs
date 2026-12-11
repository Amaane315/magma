use std::sync::{Arc, Barrier};
use ve_hal::cpu::{CpuTopology, bench_neon_fma, pin_current_thread};
use ve_hal::timer::{read_ticks, ticks_to_ns};

pub struct CoreRunResult {
    pub core_id: usize,
    pub work_iters: u64,
    pub elapsed_ns: u64,
}

pub struct SchedBenchReport {
    pub total_iters: u64,
    pub single_big_ns: u64,
    pub all_core_wall_ns: u64,
    pub speedup: f64,
    pub min_core_ns: u64,
    pub max_core_ns: u64,
    pub skew_ns: u64,
    pub per_core: Vec<CoreRunResult>,
}

pub fn run_all_core_weighted_stress(topo: &CpuTopology) -> SchedBenchReport {
    let total_iters: u64 = 3_200_000;
    let fastest = topo.fastest_core_id;

    // 1. Baseline: Single fastest Big core runs total_iters alone
    let single_big_ns = std::thread::spawn(move || {
        let _ = pin_current_thread(fastest);
        let _ = core::hint::black_box(bench_neon_fma(50_000));
        let t0 = read_ticks();
        let _ = core::hint::black_box(bench_neon_fma(total_iters));
        let t1 = read_ticks();
        ticks_to_ns(t1.saturating_sub(t0)).max(1)
    })
    .join()
    .unwrap_or(1);

    // 2. Heterogeneous All-Core Weighted Split: W_i = W * (S_i / sum(S_j))
    let n = topo.cores.len().max(1);
    let mut shares: Vec<(usize, u64)> = Vec::with_capacity(n);
    let mut assigned: u64 = 0;
    for (idx, c) in topo.cores.iter().enumerate() {
        let iters = if idx + 1 == n {
            total_iters.saturating_sub(assigned)
        } else {
            ((total_iters as f64) * c.work_share).round() as u64
        };
        assigned += iters;
        shares.push((c.id, iters));
    }

    let start_barrier = Arc::new(Barrier::new(n + 1));
    let mut handles = Vec::with_capacity(n);

    for (core_id, work_iters) in shares {
        let b = Arc::clone(&start_barrier);
        handles.push(std::thread::spawn(move || {
            let _ = pin_current_thread(core_id);
            let _ = core::hint::black_box(bench_neon_fma(30_000));
            b.wait();
            let t0 = read_ticks();
            let _ = core::hint::black_box(bench_neon_fma(work_iters));
            let t1 = read_ticks();
            CoreRunResult {
                core_id,
                work_iters,
                elapsed_ns: ticks_to_ns(t1.saturating_sub(t0)),
            }
        }));
    }

    start_barrier.wait();
    let wall_t0 = read_ticks();
    let mut per_core = Vec::with_capacity(n);
    for h in handles {
        if let Ok(res) = h.join() {
            per_core.push(res);
        }
    }
    let wall_t1 = read_ticks();
    let all_core_wall_ns = ticks_to_ns(wall_t1.saturating_sub(wall_t0)).max(1);

    let min_core_ns = per_core.iter().map(|r| r.elapsed_ns).min().unwrap_or(0);
    let max_core_ns = per_core.iter().map(|r| r.elapsed_ns).max().unwrap_or(0);
    let skew_ns = max_core_ns.saturating_sub(min_core_ns);
    let speedup = single_big_ns as f64 / all_core_wall_ns as f64;

    SchedBenchReport {
        total_iters,
        single_big_ns,
        all_core_wall_ns,
        speedup,
        min_core_ns,
        max_core_ns,
        skew_ns,
        per_core,
    }
}

pub fn format_sched_report(r: &SchedBenchReport) -> String {
    let mut out = format!(
        "=== VE-SCHED (ALL-CORE WEIGHTED NEON STRESS) ===\n\
         1x Big Core: {:.2}ms | All {} Cores: {:.2}ms | Speedup: {:.2}x\n\
         Core Sync Skew: {:.2}ms (Min {:.2}ms / Max {:.2}ms)\n  ",
        r.single_big_ns as f64 / 1_000_000.0,
        r.per_core.len(),
        r.all_core_wall_ns as f64 / 1_000_000.0,
        r.speedup,
        r.skew_ns as f64 / 1_000_000.0,
        r.min_core_ns as f64 / 1_000_000.0,
        r.max_core_ns as f64 / 1_000_000.0,
    );
    for c in &r.per_core {
        out.push_str(&format!(
            "C{}:{:.2}ms ",
            c.core_id,
            c.elapsed_ns as f64 / 1_000_000.0
        ));
    }
    out.push('\n');
    out
}
