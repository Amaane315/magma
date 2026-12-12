use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub const MAX_UI_QUADS: usize = 512;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UiQuad {
    pub rect: [f32; 4],   // x, y, w, h
    pub color: [f32; 4],  // r, g, b, a
    pub border: [f32; 4], // r, g, b, a
    pub params: [f32; 4], // radius, border_px, style_id, aux
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UiPushConstants {
    pub viewport: [f32; 2],
    pub time_sec: f32,
    pub playhead: f32,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    LiveTimeline = 0,
    IdleShell = 1,
}

pub struct TimelineState {
    pub mode: AtomicU32,
    pub playhead_bits: AtomicU32, // f32 bits in 0.0..=1.0
    pub scrubbing: AtomicBool,
    pub dirty: AtomicBool,
    pub last_width: AtomicU32,
    pub last_height: AtomicU32,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self::new()
    }
}

impl TimelineState {
    pub fn new() -> Self {
        Self {
            mode: AtomicU32::new(EngineMode::LiveTimeline as u32),
            playhead_bits: AtomicU32::new(0.22f32.to_bits()),
            scrubbing: AtomicBool::new(false),
            dirty: AtomicBool::new(true),
            last_width: AtomicU32::new(1920),
            last_height: AtomicU32::new(1080),
        }
    }

    pub fn set_mode(&self, mode: EngineMode) {
        self.mode.store(mode as u32, Ordering::Release);
        self.dirty.store(true, Ordering::Release);
    }

    pub fn get_mode(&self) -> EngineMode {
        if self.mode.load(Ordering::Acquire) == EngineMode::IdleShell as u32 {
            EngineMode::IdleShell
        } else {
            EngineMode::LiveTimeline
        }
    }

    pub fn playhead(&self) -> f32 {
        f32::from_bits(self.playhead_bits.load(Ordering::Relaxed)).clamp(0.0, 1.0)
    }

    pub fn set_playhead(&self, p: f32) {
        self.playhead_bits.store(p.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.dirty.store(true, Ordering::Release);
    }

    pub fn advance_playback(&self, dt_sec: f32) {
        if !self.scrubbing.load(Ordering::Relaxed) && self.get_mode() == EngineMode::LiveTimeline {
            let mut p = self.playhead() + dt_sec * 0.08;
            if p > 1.0 {
                p -= 1.0;
            }
            self.playhead_bits.store(p.to_bits(), Ordering::Relaxed);
        }
    }

    /// Touch action: 0=DOWN, 2=MOVE, 1=UP, 3=CANCEL
    pub fn on_touch(&self, action: i32, x: f32, y: f32) {
        let w = self.last_width.load(Ordering::Relaxed).max(1) as f32;
        let h = self.last_height.load(Ordering::Relaxed).max(1) as f32;
        let tl_top = h * 0.56;
        let track_left = w * 0.09;
        let track_right = w * 0.98;
        let track_w = (track_right - track_left).max(1.0);

        match action {
            0 => {
                if y >= tl_top {
                    self.scrubbing.store(true, Ordering::Release);
                    let norm = ((x - track_left) / track_w).clamp(0.0, 1.0);
                    self.set_playhead(norm);
                } else {
                    self.dirty.store(true, Ordering::Release);
                }
            }
            2 => {
                if self.scrubbing.load(Ordering::Acquire) {
                    let norm = ((x - track_left) / track_w).clamp(0.0, 1.0);
                    self.set_playhead(norm);
                }
            }
            1 | 3 => {
                self.scrubbing.store(false, Ordering::Release);
                self.dirty.store(true, Ordering::Release);
            }
            _ => {}
        }
    }

    /// Zero-allocation scene builder: fills pre-allocated GPU quad buffer for 1-draw-call SDF UI.
    pub fn build_quads(&self, width: f32, height: f32, out: &mut [UiQuad]) -> u32 {
        self.last_width.store(width as u32, Ordering::Relaxed);
        self.last_height.store(height as u32, Ordering::Relaxed);

        let mut n = 0usize;
        let mut push = |q: UiQuad| {
            if n < out.len() {
                out[n] = q;
                n += 1;
            }
        };

        let pad = (height * 0.014).clamp(8.0, 18.0);
        let top_reserved = height * 0.14; // leaves crisp space for live telemetry strip
        let tl_top = height * 0.57;

        // 1. Left Tool Rail (2D / 3D / FX / LUT / Export slots)
        let rail_w = width * 0.068;
        let rail_h = (tl_top - top_reserved - pad * 2.0).max(40.0);
        push(UiQuad {
            rect: [pad, top_reserved + pad, rail_w, rail_h],
            color: [0.09, 0.08, 0.09, 0.96],
            border: [0.24, 0.16, 0.14, 0.9],
            params: [10.0, 1.5, 0.0, 0.0],
        });
        let btn_cnt = 5;
        let btn_gap = 6.0;
        let btn_h = ((rail_h - 16.0 - btn_gap * (btn_cnt - 1) as f32) / btn_cnt as f32).max(16.0);
        for i in 0..btn_cnt {
            let by = top_reserved + pad + 8.0 + (i as f32) * (btn_h + btn_gap);
            let active = i == 0;
            push(UiQuad {
                rect: [pad + 8.0, by, rail_w - 16.0, btn_h],
                color: if active {
                    [0.78, 0.24, 0.10, 0.95]
                } else {
                    [0.15, 0.13, 0.14, 0.95]
                },
                border: [0.38, 0.24, 0.20, 0.85],
                params: [7.0, 1.2, 0.0, 0.0],
            });
        }

        // 2. Center 16:9 Live Preview Canvas Frame + Procedural Vulkan Video Surface (style 1.0)
        let avail_h = (tl_top - top_reserved - pad * 2.0).max(60.0);
        let max_cw = (width - rail_w * 2.0 - pad * 4.0).max(100.0);
        let mut cw = avail_h * (16.0 / 9.0);
        let mut ch = avail_h;
        if cw > max_cw {
            cw = max_cw;
            ch = cw * (9.0 / 16.0);
        }
        let cx = (width - cw) * 0.5;
        let cy = top_reserved + pad + (avail_h - ch) * 0.5;
        push(UiQuad {
            rect: [cx - 3.0, cy - 3.0, cw + 6.0, ch + 6.0],
            color: [0.05, 0.05, 0.06, 1.0],
            border: [0.85, 0.34, 0.14, 0.85],
            params: [10.0, 2.0, 0.0, 0.0],
        });
        push(UiQuad {
            rect: [cx, cy, cw, ch],
            color: [0.10, 0.08, 0.09, 1.0],
            border: [0.0, 0.0, 0.0, 0.0],
            params: [7.0, 0.0, 1.0, 0.0], // style 1.0 = Live Vulkan Procedural Preview
        });

        // 3. Right Inspector / FX Stack Panel
        let insp_x = width - pad - rail_w;
        push(UiQuad {
            rect: [insp_x, top_reserved + pad, rail_w, rail_h],
            color: [0.09, 0.08, 0.09, 0.96],
            border: [0.24, 0.16, 0.14, 0.9],
            params: [10.0, 1.5, 0.0, 0.0],
        });
        for i in 0..4 {
            let iy = top_reserved + pad + 10.0 + (i as f32) * (btn_h + btn_gap);
            let fill = 0.35 + (i as f32) * 0.16;
            push(UiQuad {
                rect: [insp_x + 8.0, iy, (rail_w - 16.0) * fill, btn_h * 0.55],
                color: [0.88, 0.36, 0.14, 0.85],
                border: [0.0, 0.0, 0.0, 0.0],
                params: [5.0, 0.0, 0.0, 0.0],
            });
        }

        // 4. Bottom Multi-Track Timeline Dock
        let tl_h = (height - tl_top - pad).max(80.0);
        push(UiQuad {
            rect: [pad, tl_top, width - pad * 2.0, tl_h],
            color: [0.07, 0.07, 0.08, 0.98],
            border: [0.26, 0.18, 0.16, 0.95],
            params: [12.0, 1.5, 0.0, 0.0],
        });

        // Time Ruler Bar + 24 Tick Marks
        let track_left = width * 0.09;
        let track_right = width * 0.98;
        let track_w = (track_right - track_left).max(100.0);
        let ruler_h = (tl_h * 0.13).clamp(20.0, 32.0);
        push(UiQuad {
            rect: [track_left, tl_top + 4.0, track_w, ruler_h],
            color: [0.11, 0.10, 0.11, 1.0],
            border: [0.20, 0.18, 0.19, 0.8],
            params: [5.0, 1.0, 0.0, 0.0],
        });
        let ticks = 24;
        for t in 0..=ticks {
            let tx = track_left + (t as f32 / ticks as f32) * track_w;
            let major = t % 4 == 0;
            let th = if major { ruler_h * 0.55 } else { ruler_h * 0.28 };
            push(UiQuad {
                rect: [tx, tl_top + 4.0 + ruler_h - th, 2.0, th],
                color: if major {
                    [0.72, 0.62, 0.56, 0.9]
                } else {
                    [0.36, 0.32, 0.32, 0.7]
                },
                border: [0.0, 0.0, 0.0, 0.0],
                params: [1.0, 0.0, 0.0, 0.0],
            });
        }

        // 4 Tracks: V2 Overlay, V1 Main 4K, FX Fused Pass, A1 NEON Audio
        let tracks_y0 = tl_top + ruler_h + 10.0;
        let track_gap = 6.0;
        let row_h = ((tl_h - ruler_h - 18.0 - track_gap * 3.0) / 4.0).max(20.0);
        let header_w = (track_left - pad - 10.0).max(24.0);

        let track_accents: [[f32; 4]; 4] = [
            [0.32, 0.56, 0.95, 0.95], // V2 Overlay
            [0.92, 0.36, 0.14, 0.95], // V1 Main 4K
            [0.72, 0.34, 0.92, 0.95], // FX Fused Pass
            [0.14, 0.62, 0.44, 0.95], // A1 Audio
        ];

        for row in 0..4 {
            let ry = tracks_y0 + (row as f32) * (row_h + track_gap);
            // Track Header Badge
            push(UiQuad {
                rect: [pad + 6.0, ry, header_w, row_h],
                color: [0.13, 0.12, 0.13, 1.0],
                border: track_accents[row],
                params: [6.0, 1.5, 0.0, 0.0],
            });
            // Track Lane Background
            push(UiQuad {
                rect: [track_left, ry, track_w, row_h],
                color: [0.10, 0.095, 0.105, 0.95],
                border: [0.18, 0.17, 0.18, 0.6],
                params: [6.0, 1.0, 0.0, 0.0],
            });
        }

        // Sample Multi-Layer Clips on Tracks (with Trim Handles + Audio Waveform style 2.0)
        let clips: [(usize, f32, f32, [f32; 4], f32, f32); 7] = [
            (0, 0.12, 0.24, [0.18, 0.34, 0.62, 0.95], 0.0, 0.0),
            (0, 0.52, 0.30, [0.20, 0.38, 0.68, 0.95], 0.0, 0.0),
            (1, 0.02, 0.40, [0.64, 0.22, 0.10, 0.96], 0.0, 0.0),
            (1, 0.44, 0.52, [0.72, 0.26, 0.11, 0.96], 0.0, 0.0),
            (2, 0.08, 0.32, [0.44, 0.18, 0.58, 0.92], 0.0, 0.0),
            (2, 0.48, 0.36, [0.48, 0.20, 0.64, 0.92], 0.0, 0.0),
            (3, 0.02, 0.94, [0.09, 0.24, 0.19, 0.96], 2.0, 1.0), // style 2.0 = Waveform
        ];

        for (row, start, dur, col, style, aux) in clips {
            let ry = tracks_y0 + (row as f32) * (row_h + track_gap) + 3.0;
            let cx = track_left + start * track_w;
            let cw = (dur * track_w).max(14.0);
            let ch = (row_h - 6.0).max(12.0);
            push(UiQuad {
                rect: [cx, ry, cw, ch],
                color: col,
                border: [0.95, 0.85, 0.78, 0.45],
                params: [6.0, 1.2, style, aux],
            });
            // Left & Right Trim Handles
            push(UiQuad {
                rect: [cx + 2.0, ry + 4.0, 4.0, (ch - 8.0).max(4.0)],
                color: [1.0, 0.88, 0.75, 0.75],
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
            push(UiQuad {
                rect: [cx + cw - 6.0, ry + 4.0, 4.0, (ch - 8.0).max(4.0)],
                color: [1.0, 0.88, 0.75, 0.75],
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
        }

        // 5. Glowing Playhead Needle + Scrub Head
        let ph_x = track_left + self.playhead() * track_w;
        let scrub_active = self.scrubbing.load(Ordering::Relaxed);
        let ph_col = if scrub_active {
            [1.0, 0.85, 0.25, 1.0]
        } else {
            [1.0, 0.36, 0.14, 1.0]
        };
        push(UiQuad {
            rect: [ph_x - 8.0, tl_top + 2.0, 16.0, ruler_h + 4.0],
            color: ph_col,
            border: [1.0, 0.96, 0.90, 0.9],
            params: [5.0, 1.5, 0.0, 0.0],
        });
        push(UiQuad {
            rect: [ph_x - 1.5, tl_top + ruler_h + 4.0, 3.0, (tl_h - ruler_h - 8.0).max(20.0)],
            color: ph_col,
            border: [0.0, 0.0, 0.0, 0.0],
            params: [1.5, 0.0, 0.0, 0.0],
        });

        n as u32
    }
}
