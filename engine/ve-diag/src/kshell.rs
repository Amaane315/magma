use crate::{flight_disk, klog};
use std::fs::File;
use std::io::{BufRead, BufReader};

pub fn exec_cmd(raw_cmd: &str, hud_text: &str) -> String {
    let trimmed = raw_cmd.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("help") {
        return "MAGMA KERNEL v8 DEBUG SHELL (Direct-to-Disk Flight Recorder)\n\
                Commands:\n\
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
