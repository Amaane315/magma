use crate::{flight_disk, klog};
use std::fs::File;
use std::io::{BufRead, BufReader};

pub fn exec_cmd(raw_cmd: &str, hud_text: &str) -> String {
    let trimmed = raw_cmd.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("help") {
        return "MAGMA KERNEL v9 DEBUG SHELL (Direct-to-Disk Flight Recorder)\n\
                Commands:\n\
                  bench        - Live 8-Core RAM BW + 1080p NV12 + SAD Silicon Benchmark\n\
                  vfi          - Last Export Quality, Flicker Luma-Jump & RAM/FD Leak Audit\n\
                  top          - Ranked KTrace bottleneck profiler (% + avg/max/tot)\n\
                  frames [N]   - Last N exact per-frame timing + CPU MHz + Temp records\n\
                  spikes [N]   - Last N slow frames (>20ms) with exact culprit pinpointed\n\
                  proxy        - Proxy transcode audit, PlaneAudit & stage times\n\
                  audio        - AAudio status, sample rate, XRuns & AUD_OUT latency\n\
                  health       - Last 25 CPU per-thread core, GPU, RAM & FD leak records\n\
                  freq         - Live HUD, CPU Big/Lit MHz, Thermal & Histogram\n\
                  grep <word>  - Search entire disk flight log (ktrace_session.log)\n\
                  tail [N]     - Last N raw disk flight-recorder lines\n\
                  ls           - List saved dumps & flight logs in <cache>/magma_tmp/\n\
                  cat <file>   - Read tail (80 lines) of a saved dump/log in magma_tmp/\n\
                  export       - Export pipeline & mux logs\n\
                  rmtmp        - Delete disk logs/dumps/.pkt files (keep proxies)\n\
                  rmall        - Delete ALL logs, temp files AND cached .mp4 proxies\n\
                  clear        - Clear in-memory KLOG ring & stage counters"
            .to_string();
    }

    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let verb = parts.next().unwrap_or("").to_ascii_lowercase();
    let arg = parts.next().unwrap_or("").trim();

    match verb.as_str() {
        "top" | "prof" | "bottleneck" => {
            format!("{}\n{}", klog::format_stage_summary(), hud_text)
        }
        "freq" | "hud" | "stat" => hud_text.to_string(),
        "frames" | "f" => {
            let n = arg.parse::<usize>().unwrap_or(28).clamp(5, 120);
            let lines = flight_disk::read_filtered_tail(|l| l.starts_with("F#"), n);
            if lines.is_empty() {
                "No frame records on disk yet (play/scrub video first).".to_string()
            } else {
                format!(
                    "=== LAST {} EXACT FRAMES (DISK FLIGHT LOG) ===\n{}",
                    lines.len(),
                    lines.join("\n")
                )
            }
        }
        "spikes" | "lag" | "drops" => {
            let n = arg.parse::<usize>().unwrap_or(30).clamp(5, 120);
            let lines = flight_disk::read_filtered_tail(
                |l| {
                    (l.starts_with("F#") && !l.contains("OK"))
                        || l.contains("[FRAMETM")
                        || l.contains("[VID-LAG")
                        || l.contains("[THERM")
                },
                n,
            );
            if lines.is_empty() {
                "0 spikes/drops/thermal events recorded in this session!".to_string()
            } else {
                format!(
                    "=== SPIKES / DROPS / LAG CULPRITS ({}) ===\n{}",
                    lines.len(),
                    lines.join("\n")
                )
            }
        }
        "proxy" => {
            let lines = flight_disk::read_filtered_tail(
                |l| l.contains("[PROXY") || l.contains("[MP4"),
                40,
            );
            format!(
                "{}\n=== PROXY DISK LOGS ({}) ===\n{}",
                klog::format_stage_summary(),
                lines.len(),
                lines.join("\n")
            )
        }
        "audio" | "aud" => {
            let lines = flight_disk::read_filtered_tail(|l| l.contains("[AAUDIO"), 40);
            format!(
                "{}\n=== AAUDIO DISK LOGS ({}) ===\n{}",
                klog::format_stage_summary(),
                lines.len(),
                if lines.is_empty() {
                    "(no AAudio events yet)".to_string()
                } else {
                    lines.join("\n")
                }
            )
        }
        "grep" | "find" => {
            if arg.is_empty() {
                return "Usage: grep <keyword> (e.g. grep VPU_SEEK or grep DROP)".to_string();
            }
            let needle = arg.to_ascii_lowercase();
            let lines = flight_disk::read_filtered_tail(
                |l| l.to_ascii_lowercase().contains(&needle),
                50,
            );
            if lines.is_empty() {
                format!("No matches for '{arg}' in disk flight log.")
            } else {
                format!("=== GREP '{arg}' ({} matches) ===\n{}", lines.len(), lines.join("\n"))
            }
        }
        "tail" => {
            let n = arg.parse::<usize>().unwrap_or(40).clamp(5, 150);
            let lines = flight_disk::read_filtered_tail(|_| true, n);
            format!("=== TAIL {} (ktrace_session.log) ===\n{}", lines.len(), lines.join("\n"))
        }
        "cat" | "read" => {
            if arg.is_empty() || arg.contains('/') || arg.contains("..") {
                return "Usage: cat <filename> (use 'ls' to see files in magma_tmp/)".to_string();
            }
            flight_disk::flush();
            let Some(dir) = flight_disk::tmp_dir() else {
                return "tmp_dir not initialized".to_string();
            };
            let p1 = dir.join("session_logs").join(arg);
            let path = if p1.exists() { p1 } else { dir.join(arg) };
            let Ok(f) = File::open(&path) else {
                return format!("File not found: {}", path.display());
            };
            let mut ring = std::collections::VecDeque::with_capacity(81);
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if ring.len() >= 80 {
                    ring.pop_front();
                }
                ring.push_back(line);
            }
            format!(
                "=== {} (last {} lines) ===\n{}",
                arg,
                ring.len(),
                ring.into_iter().collect::<Vec<_>>().join("\n")
            )
        }
        "uilog" => {
            if !arg.is_empty() {
                klog::log(klog::KLevel::Info, "UI-ACT", arg);
            }
            "OK".to_string()
        }
        "health" | "mem" | "cores" => {
            let lines = flight_disk::read_filtered_tail(|l| l.contains("[HEALTH]"), 25);
            if lines.is_empty() {
                "No [HEALTH] snapshots yet (wait 2s).".to_string()
            } else {
                format!("=== HEALTH: CORES / GPU / RAM / FD ({}) ===\n{}", lines.len(), lines.join("\n"))
            }
        }
        "bench" | "benchmark" => run_silicon_bench(),
        "vfi" | "audit" => {
            let lines = flight_disk::read_filtered_tail(
                |l| l.contains("[RIFE") || l.contains("V9-AUDIT") || l.contains("Mux summary"),
                30,
            );
            format!(
                "{}=== VFI / RIFE AUDIT LOGS ({}) ===\n{}",
                klog::format_export_audit(),
                lines.len(),
                if lines.is_empty() {
                    "(no VFI logs yet)".to_string()
                } else {
                    lines.join("\n")
                }
            )
        }
        "export" | "exp" => {
            let lines = flight_disk::read_filtered_tail(|l| l.contains("[EXPORT"), 50);
            format!(
                "{}\n=== EXPORT DISK LOGS ({}) ===\n{}",
                klog::format_stage_summary(),
                lines.len(),
                if lines.is_empty() {
                    "(no export events yet)".to_string()
                } else {
                    lines.join("\n")
                }
            )
        }
        "ls" | "tmp" | "dumps" => flight_disk::list_tmp_files(),
        "rmtmp" | "clean" => flight_disk::wipe_tmp_logs_and_stale(),
        "rmall" | "purge" => flight_disk::wipe_all_tmp(),
        "clear" | "cls" => {
            klog::clear();
            "In-memory KLOG ring & KTrace stage counters cleared.".to_string()
        }
        _ => format!("Unknown command '{verb}'. Type 'help' for available commands."),
    }
}

fn run_silicon_bench() -> String {
    use ve_hal::timer::{read_ticks, ticks_to_ns};

    let (m0, sw0, fd0) = crate::sensors::quick_mem_fd();

    // 1. 8-Core Parallel DRAM Streaming Bandwidth (8 x 2MB x 4 passes = 64MB R+W)
    let t_bw0 = read_ticks();
    let n_thr = 8usize;
    let mut handles = Vec::with_capacity(n_thr);
    for tid in 0..n_thr {
        handles.push(std::thread::spawn(move || -> u64 {
            let len = 256 * 1024; // 2MB of u64
            let mut src = vec![0x0102_0304_0506_0708u64 ^ (tid as u64); len];
            let mut dst = vec![0u64; len];
            let mut acc = 0u64;
            for pass in 0..4u64 {
                for i in 0..len {
                    let v = src[i].wrapping_add(pass);
                    dst[i] = v;
                    acc = acc.wrapping_add(v);
                }
                std::mem::swap(&mut src, &mut dst);
            }
            core::hint::black_box(acc)
        }));
    }
    let mut bw_sink = 0u64;
    for h in handles {
        if let Ok(v) = h.join() {
            bw_sink = bw_sink.wrapping_add(v);
        }
    }
    let bw_ms = (ticks_to_ns(read_ticks().saturating_sub(t_bw0)) as f64 / 1e6).max(0.01);
    // 8 threads * 4 passes * 2MB read + 2MB write = 128 MB total memory traffic
    let bw_gbs = (128.0 / 1024.0) / (bw_ms / 1000.0);

    // 2. 48x48 SAD Motion/Static Detector Latency (500x)
    let a = vec![110u8; 48 * 48 * 3];
    let b = vec![124u8; 48 * 48 * 3];
    let t_sad0 = read_ticks();
    let mut sad_acc = 0u64;
    for _ in 0..500 {
        let mut s = 0u64;
        for i in 0..a.len() {
            s += (a[i] as i32 - b[i] as i32).unsigned_abs() as u64;
        }
        sad_acc = sad_acc.wrapping_add(core::hint::black_box(s));
    }
    let sad_us = (ticks_to_ns(read_ticks().saturating_sub(t_sad0)) as f64 / 1e3) / 500.0;

    // 3. 1080p (1080x1920) RGB24 -> BT.709 Luma 1-Core vs 6-Core Parallel
    let w = 1080usize;
    let h = 1920usize;
    let rgb = vec![128u8; w * h * 3];
    let mut y1 = vec![0u8; w * h];
    let t_1c0 = read_ticks();
    for i in 0..(w * h) {
        let r = rgb[i * 3] as u32;
        let g = rgb[i * 3 + 1] as u32;
        let bl = rgb[i * 3 + 2] as u32;
        y1[i] = ((47 * r + 157 * g + 16 * bl + 128) >> 8).saturating_add(16) as u8;
    }
    let c1_ms = (ticks_to_ns(read_ticks().saturating_sub(t_1c0)) as f64 / 1e6).max(0.01);

    let mut y6 = vec![0u8; w * h];
    let t_6c0 = read_ticks();
    std::thread::scope(|s| {
        let chunk_px = (w * h) / 6;
        for (idx, dst_chunk) in y6.chunks_mut(chunk_px).enumerate() {
            let start = idx * chunk_px;
            let src_chunk = &rgb[start * 3..(start + dst_chunk.len()) * 3];
            s.spawn(move || {
                for i in 0..dst_chunk.len() {
                    let r = src_chunk[i * 3] as u32;
                    let g = src_chunk[i * 3 + 1] as u32;
                    let bl = src_chunk[i * 3 + 2] as u32;
                    dst_chunk[i] = ((47 * r + 157 * g + 16 * bl + 128) >> 8).saturating_add(16) as u8;
                }
            });
        }
    });
    let c6_ms = (ticks_to_ns(read_ticks().saturating_sub(t_6c0)) as f64 / 1e6).max(0.01);
    let _ = core::hint::black_box(bw_sink ^ sad_acc ^ (y1[0] as u64) ^ (y6[0] as u64));

    drop(rgb);
    drop(y1);
    drop(y6);
    let (m1, sw1, fd1) = crate::sensors::quick_mem_fd();

    let summary = format!(
        "8C-RAM={bw_gbs:.2}GB/s({bw_ms:.1}ms) | SAD48={sad_us:.1}us | 1080pY 1C={c1_ms:.2}ms vs 6C={c6_ms:.2}ms({:.2}x) | Mem {:.1}->{:.1}MB FD {}->{}",
        c1_ms / c6_ms,
        m0,
        m1,
        fd0,
        fd1
    );
    klog::log(klog::KLevel::Info, "BENCH", &summary);

    format!(
        "=== MAGMA KERNEL v9 SILICON BENCHMARK ===\n         1. 8-Core DRAM Stream (128MB) : {bw_gbs:.2} GB/s ({bw_ms:.1} ms)\n         2. 48x48 SAD Motion Classifier: {sad_us:.1} us/frame\n         3. 1080p Y-Plane (2.07M px)   : 1-Core={c1_ms:.2}ms | 6-Core={c6_ms:.2}ms ({:.2}x speedup)\n         4. Alloc/Free Leak Check      : Priv {m0:.1}->{m1:.1}MB (Swp {sw0:.1}->{sw1:.1}MB) | FD {fd0}->{fd1}\n         {}",
        c1_ms / c6_ms,
        klog::format_export_audit()
    )
}
