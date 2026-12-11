pub mod cold_disk;
pub mod tlsf;

use ve_hal::timer::{read_ticks, ticks_to_ns};

pub struct MemBenchReport {
    pub ram: cold_disk::RamBudget,
    pub tlsf_ops: u32,
    pub tlsf_avg_ns: u64,
    pub tlsf_leaked_bytes: u32,
    pub cold_tmp_status: String,
}

pub fn run_m1_mem_benchmark(cache_dir: &str) -> MemBenchReport {
    let ram = cold_disk::probe_ram_budget();
    let mut arena = tlsf::TlsfArena::new(4 * 1024 * 1024);

    let ops: u32 = 8_192;
    let mut active: Vec<tlsf::TlsfHandle> = Vec::with_capacity(64);
    let mut seed: u32 = 0x1357_9BDF;

    let t0 = read_ticks();
    for i in 0..ops {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let req = 64 + (seed % 16384);
        if let Some(h) = arena.alloc(req) {
            arena.slice_mut(h)[0] = (i & 0xFF) as u8;
            active.push(h);
        }
        if active.len() >= 48 {
            if let Some(h) = active.pop() {
                arena.free(h);
            }
        }
    }
    while let Some(h) = active.pop() {
        arena.free(h);
    }
    let t1 = read_ticks();
    let total_ns = ticks_to_ns(t1.saturating_sub(t0));
    let avg_ns = total_ns / (ops as u64 * 2).max(1);

    let cold_tmp_status = match cold_disk::verify_cold_tmp_mmap(cache_dir) {
        Ok(s) => s,
        Err(e) => format!("ERR ({e})"),
    };

    MemBenchReport {
        ram,
        tlsf_ops: ops,
        tlsf_avg_ns: avg_ns,
        tlsf_leaked_bytes: arena.used_bytes(),
        cold_tmp_status,
    }
}

pub fn format_mem_report(r: &MemBenchReport) -> String {
    format!(
        "=== VE-MEM (O(1) TLSF + COLD TMP) ===\n\
         RAM: {} MB avail / {} MB total | Engine Cap: {} MB\n\
         TLSF 4MB Arena ({}x2 ops): ~{} ns/op | Leaks: {} B\n\
         Cold tmp/ Disk: {}\n",
        r.ram.avail_mb,
        r.ram.total_mb,
        r.ram.engine_cap_mb,
        r.tlsf_ops,
        r.tlsf_avg_ns,
        r.tlsf_leaked_bytes,
        r.cold_tmp_status
    )
}
