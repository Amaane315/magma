pub mod cpu;
pub mod timer;

pub fn format_cpu_report(topo: &cpu::CpuTopology) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== TENSOMIC MAGMA | CPU SILICON ({} cores | Fastest: C{} | CNTFRQ: {} MHz) ===\n",
        topo.cores.len(),
        topo.fastest_core_id,
        timer::tick_freq_hz() / 1_000_000
    ));
    for c in &topo.cores {
        let freq_str = if c.max_freq_khz > 0 {
            format!("{} MHz", c.max_freq_khz / 1000)
        } else {
            "sysfs-hidden".to_string()
        };
        out.push_str(&format!(
            "  Core {:>2} [{:<6}] | {:>12} | NEON: {:>4.2}ms | S_i={:.2} | Share={:>4.1}%\n",
            c.id,
            format!("{:?}", c.tier),
            freq_str,
            c.bench_ns as f64 / 1_000_000.0,
            c.score,
            c.work_share * 100.0
        ));
    }
    out
}
