pub mod adpf;
pub mod android_api;
pub mod cpu;
pub mod timer;

pub fn format_cpu_report(topo: &cpu::CpuTopology, api: &android_api::AndroidApiCaps) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== TENSOMIC MAGMA | API {} | ADPF:{} THRM:{} VPU:{} AAUDIO:{} ===\n",
        api.sdk_int, api.has_adpf, api.has_thermal, api.has_mediandk, api.has_aaudio
    ));
    out.push_str(&format!(
        "CPU ({} cores | Fastest: C{} | CNTFRQ: {} MHz):\n",
        topo.cores.len(),
        topo.fastest_core_id,
        timer::tick_freq_hz() / 1_000_000
    ));
    for c in &topo.cores {
        let freq_str = if c.max_freq_khz > 0 {
            format!("{} MHz", c.max_freq_khz / 1000)
        } else {
            "hidden".to_string()
        };
        out.push_str(&format!(
            "  C{:>2} [{:<6}] {:>8} | {:>4.2}ms | S={:.2} | W={:>4.1}%\n",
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
