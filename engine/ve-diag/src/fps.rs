use crate::klog::{self, KLevel};
use crate::sensors;
use std::sync::{Mutex, OnceLock};
use ve_hal::adpf::ThermalMonitor;

const WINDOW: usize = 120;

static THERMAL: OnceLock<Option<ThermalMonitor>> = OnceLock::new();

fn thermal_label() -> &'static str {
    THERMAL
        .get_or_init(ThermalMonitor::open)
        .as_ref()
        .map(|t| t.status_label())
        .unwrap_or("N/A")
}

#[derive(Clone, Copy, Default)]
pub struct VideoTelemetry {
    pub active: bool,
    pub is_sw: bool,
    pub is_proxy: bool,
    pub proxy_pct: u8, // 0..100 building, 255 = idle
    pub video_fps: f32,
    pub decode_ms: f32,
    pub width: u32,
    pub height: u32,
    pub dropped_frames: u64,
    pub ahb_hit_pct: f32,
    pub ahb_slots: u32,
}

#[derive(Clone, Copy, Default)]
pub struct FrameSample {
    pub total_ns: u64,
    pub cpu_rec_ns: u64,
    pub acq_wait_ns: u64,
    pub gpu_hw_ns: u64,
    pub pres_ns: u64,
}

#[derive(Clone, Copy, Default)]
pub struct FpsSnapshot {
    pub total_frames: u64,
    pub pinned_core: usize,
    pub little_core: usize,
    pub adpf_active: bool,
    pub target_hz: f64,
    pub fps_avg: f64,
    pub fps_1pct_low: f64,
    pub avg_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub jitter_ms: f64,
    pub cpu_rec_us: f64,
    pub acq_wait_ms: f64,
    pub gpu_hw_us: f64,
    pub pres_us: f64,
    pub spikes: u64,
    pub drops: u64,
    pub flickers: u64,
    pub last_bar: [u8; 32],
    pub video: VideoTelemetry,
}

struct FpsState {
    samples: [FrameSample; WINDOW],
    cursor: usize,
    filled: usize,
    total_frames: u64,
    pinned_core: usize,
    little_core: usize,
    adpf_active: bool,
    target_ns: u64,
    spikes: u64,
    drops: u64,
    flickers: u64,
    last_spike_log_frame: u64,
    video: VideoTelemetry,
}

pub struct FpsMonitor {
    inner: Mutex<FpsState>,
}

impl Default for FpsMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl FpsMonitor {
    pub fn new() -> Self {
        let mut vid = VideoTelemetry::default();
        vid.proxy_pct = 255;
        Self {
            inner: Mutex::new(FpsState {
                samples: [FrameSample::default(); WINDOW],
                cursor: 0,
                filled: 0,
                total_frames: 0,
                pinned_core: 0,
                little_core: 0,
                adpf_active: false,
                target_ns: 16_666_667,
                spikes: 0,
                drops: 0,
                flickers: 0,
                last_spike_log_frame: 0,
                video: vid,
            }),
        }
    }

    pub fn set_render_context(&self, core_id: usize, little_core: usize, adpf_active: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.pinned_core = core_id;
            g.little_core = little_core;
            g.adpf_active = adpf_active;
        }
    }

    pub fn update_video_telemetry(&self, vt: VideoTelemetry) {
        if let Ok(mut g) = self.inner.lock() {
            g.video = vt;
        }
    }

    pub fn record_flicker(&self, reason: &str) {
        if let Ok(mut g) = self.inner.lock() {
            g.flickers += 1;
            let f = g.total_frames;
            let fl = g.flickers;
            drop(g);
            klog::log(
                KLevel::Warn,
                "SWAPCHN",
                &format!("FLICKER/ANOMALY #{fl} at frame={f}: {reason}"),
            );
        }
    }

    pub fn push_frame(&self, s: FrameSample) {
        let mut spike_msg: Option<(KLevel, String)> = None;
        if let Ok(mut g) = self.inner.lock() {
            let idx = g.cursor;
            g.samples[idx] = s;
            g.cursor = (idx + 1) % WINDOW;
            if g.filled < WINDOW {
                g.filled += 1;
            }
            g.total_frames += 1;

            if g.total_frames == 60 {
                let mut sorted: Vec<u64> = g.samples[..g.filled].iter().map(|x| x.total_ns).collect();
                sorted.sort_unstable();
                let med = sorted[sorted.len() / 2];
                g.target_ns = if med < 9_800_000 {
                    8_333_333
                } else if med < 13_000_000 {
                    11_111_111
                } else {
                    16_666_667
                };
                let hz = 1_000_000_000.0 / g.target_ns as f64;
                klog::log(
                    KLevel::Info,
                    "DISPLAY",
                    &format!("Locked refresh target: {hz:.1} Hz (median={:.2}ms)", med as f64 / 1e6),
                );
            }

            if g.total_frames > 20 {
                let spike_thresh = (g.target_ns * 135) / 100;
                let drop_thresh = (g.target_ns * 180) / 100;
                if s.total_ns >= drop_thresh {
                    g.drops += 1;
                    g.spikes += 1;
                    if g.total_frames.saturating_sub(g.last_spike_log_frame) >= 5 {
                        g.last_spike_log_frame = g.total_frames;
                        spike_msg = Some((
                            KLevel::Err,
                            format!(
                                "DROP f={} tot={:.2}ms | cpu={:.0}us gpu={:.0}us acq={:.2}ms pres={:.0}us",
                                g.total_frames,
                                s.total_ns as f64 / 1e6,
                                s.cpu_rec_ns as f64 / 1e3,
                                s.gpu_hw_ns as f64 / 1e3,
                                s.acq_wait_ns as f64 / 1e6,
                                s.pres_ns as f64 / 1e3,
                            ),
                        ));
                    }
                } else if s.total_ns >= spike_thresh {
                    g.spikes += 1;
                    if g.total_frames.saturating_sub(g.last_spike_log_frame) >= 15 {
                        g.last_spike_log_frame = g.total_frames;
                        spike_msg = Some((
                            KLevel::Warn,
                            format!(
                                "SPIKE f={} tot={:.2}ms | cpu={:.0}us gpu={:.0}us acq={:.2}ms pres={:.0}us",
                                g.total_frames,
                                s.total_ns as f64 / 1e6,
                                s.cpu_rec_ns as f64 / 1e3,
                                s.gpu_hw_ns as f64 / 1e3,
                                s.acq_wait_ns as f64 / 1e6,
                                s.pres_ns as f64 / 1e3,
                            ),
                        ));
                    }
                }
            }
        }

        if let Some((lvl, msg)) = spike_msg {
            klog::log(lvl, "FRAMETM", &msg);
        }
    }

    pub fn snapshot(&self) -> FpsSnapshot {
        let mut out = FpsSnapshot::default();
        if let Ok(g) = self.inner.lock() {
            out.total_frames = g.total_frames;
            out.pinned_core = g.pinned_core;
            out.little_core = g.little_core;
            out.adpf_active = g.adpf_active;
            out.target_hz = 1_000_000_000.0 / g.target_ns.max(1) as f64;
            out.spikes = g.spikes;
            out.drops = g.drops;
            out.flickers = g.flickers;
            out.video = g.video;

            let n = g.filled;
            if n == 0 {
                return out;
            }

            let mut totals = Vec::with_capacity(n);
            let mut sum_tot = 0u128;
            let mut sum_cpu = 0u128;
            let mut sum_acq = 0u128;
            let mut sum_gpu = 0u128;
            let mut sum_pres = 0u128;

            for i in 0..n {
                let s = g.samples[i];
                totals.push(s.total_ns);
                sum_tot += s.total_ns as u128;
                sum_cpu += s.cpu_rec_ns as u128;
                sum_acq += s.acq_wait_ns as u128;
                sum_gpu += s.gpu_hw_ns as u128;
                sum_pres += s.pres_ns as u128;
            }

            totals.sort_unstable();
            let avg_ns = (sum_tot / n as u128) as f64;
            let p99_ns = totals[(n * 99 / 100).min(n - 1)] as f64;
            let max_ns = *totals.last().unwrap_or(&1) as f64;

            let mut jitter_sum = 0.0f64;
            for &v in &totals {
                jitter_sum += (v as f64 - avg_ns).abs();
            }

            out.avg_ms = avg_ns / 1e6;
            out.p99_ms = p99_ns / 1e6;
            out.max_ms = max_ns / 1e6;
            out.jitter_ms = (jitter_sum / n as f64) / 1e6;
            out.fps_avg = if avg_ns > 0.0 { 1e9 / avg_ns } else { 0.0 };
            out.fps_1pct_low = if p99_ns > 0.0 { 1e9 / p99_ns } else { 0.0 };
            out.cpu_rec_us = (sum_cpu as f64 / n as f64) / 1e3;
            out.acq_wait_ms = (sum_acq as f64 / n as f64) / 1e6;
            out.gpu_hw_us = (sum_gpu as f64 / n as f64) / 1e3;
            out.pres_us = (sum_pres as f64 / n as f64) / 1e3;

            let base = g.target_ns.max(1) as f64;
            for k in 0..32 {
                if k < n {
                    let pos = (g.cursor + WINDOW - 1 - (31 - k).min(n - 1)) % WINDOW;
                    let ratio = g.samples[pos].total_ns as f64 / base;
                    let lvl = if ratio <= 0.85 {
                        0
                    } else if ratio <= 1.03 {
                        2
                    } else if ratio <= 1.15 {
                        3
                    } else if ratio <= 1.30 {
                        4
                    } else if ratio <= 1.50 {
                        5
                    } else if ratio <= 1.80 {
                        6
                    } else {
                        7
                    };
                    out.last_bar[k] = lvl;
                }
            }
        }
        out
    }

    fn diagnose(s: &FpsSnapshot, temp_c: f32) -> &'static str {
        if temp_c >= 46.0 {
            "THERMAL_THROTTLE"
        } else if s.video.proxy_pct <= 100 {
            "BUILDING_720P_PROXY"
        } else if s.video.active && s.video.is_sw && s.video.video_fps > 0.1 && s.video.video_fps < 20.0 {
            "4K_SW_DECODE_CAP"
        } else if s.cpu_rec_us >= 4_000.0 {
            "CPU_REC_BOUND"
        } else if s.pres_us >= 6_000.0 {
            "SF_PRESENT_STALL"
        } else if s.drops > 2 {
            "VSYNC_DROP_SEEN"
        } else {
            "OK:LOCKED"
        }
    }

    pub fn format_compact_pill(&self) -> String {
        let s = self.snapshot();
        let hw = sensors::sample_sensors(s.little_core, s.pinned_core);
        let temp_s = if hw.temp_c > 0.1 {
            format!("{:.0}C", hw.temp_c)
        } else {
            thermal_label().to_string()
        };
        format!(
            "UI:{:.0}Hz FOOT:{:.0}MB {}",
            s.fps_avg, hw.priv_dirty_mb, temp_s
        )
    }

    pub fn format_hud(&self) -> String {
        let s = self.snapshot();
        let hw = sensors::sample_sensors(s.little_core, s.pinned_core);
        const BARS: [char; 8] = ['_', '.', '-', '=', '+', '*', '#', '!'];
        let mut graph = String::with_capacity(32);
        for b in s.last_bar {
            graph.push(BARS[(b as usize).min(7)]);
        }
        let (total_logs, warns, errs) = klog::counts();
        let temp_s = if hw.temp_c > 0.1 {
            format!("{:.1}C({})", hw.temp_c, thermal_label())
        } else {
            thermal_label().to_string()
        };
        let clk_s = if hw.big_mhz > 0 || hw.little_mhz > 0 {
            format!("Big:{}MHz Lit:{}MHz", hw.big_mhz, hw.little_mhz)
        } else {
            "Clks:locked".to_string()
        };
        let diag = Self::diagnose(&s, hw.temp_c);

        let vid_line = if s.video.active {
            let mode = if s.video.is_proxy {
                "HW-PROXY"
            } else if s.video.is_sw {
                "SW-ALL8"
            } else {
                "HW-VPU"
            };
            let pxy = if s.video.proxy_pct <= 100 {
                format!(" | PROXY:{}%", s.video.proxy_pct)
            } else if s.video.is_proxy {
                " | PROXY:ACTIVE".to_string()
            } else {
                String::new()
            };
            format!(
                "VIDEO: {:.1}fps ({} {}x{}) | dec={:.1}ms drp={} | AHB:{:.1}%({}/32){}",
                s.video.video_fps,
                mode,
                s.video.width,
                s.video.height,
                s.video.decode_ms,
                s.video.dropped_frames,
                s.video.ahb_hit_pct,
                s.video.ahb_slots,
                pxy
            )
        } else {
            "VIDEO: IDLE (import video on MEDIA/EDIT tab)".to_string()
        };

        format!(
            "UI-FPS:{:>5.1} (1%Low:{:>5.1}) | {:.0}Hz C{} | DIAG:[{}] | {}\n\
             {}\n\
             MEM(iOS-Foot): Priv:{:.1}MB PSS:{:.1}MB RSS:{:.1}MB Swap:{:.1}MB | THR:{}\n\
             SILICON: {} | ProcCPU:{:.1}% | MajFlt:{} MinFlt:{}\n\
             FRAME: Avg {:>5.2}ms | P99 {:>5.2}ms | Max {:>5.2}ms | Jit ±{:.2}ms | F#{}\n\
             STAGE: CPU {:>4.0}us | GPU-HW {:>4.0}us | ACQ {:>4.2}ms | PRES {:>4.0}us\n\
             ALERT: Spikes:{} Drops:{} Flicker:{} | KLOG:{} (W:{} E:{})\n\
             GRAPH: [{}]",
            s.fps_avg,
            s.fps_1pct_low,
            s.target_hz,
            s.pinned_core,
            diag,
            temp_s,
            vid_line,
            hw.priv_dirty_mb,
            hw.pss_mb,
            hw.rss_mb,
            hw.swap_mb,
            hw.threads,
            clk_s,
            hw.proc_cpu_pct,
            hw.maj_faults,
            hw.min_faults,
            s.avg_ms,
            s.p99_ms,
            s.max_ms,
            s.jitter_ms,
            s.total_frames,
            s.cpu_rec_us,
            s.gpu_hw_us,
            s.acq_wait_ms,
            s.pres_us,
            s.spikes,
            s.drops,
            s.flickers,
            total_logs,
            warns,
            errs,
            graph
        )
    }
}
