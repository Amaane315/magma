use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use ve_diag::{KLevel, klog};
use ve_media::{DecodedVideoFrame, VideoPlayer};

pub const MAX_UI_QUADS: usize = 512;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UiQuad {
    pub rect: [f32; 4],   // x, y, w, h
    pub color: [f32; 4],  // r, g, b, a
    pub border: [f32; 4], // r, g, b, a
    pub params: [f32; 4], // radius, border_px, style_id, aux/label_id
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UiPushConstants {
    pub viewport: [f32; 2],
    pub time_sec: f32,
    pub playhead: f32,
    pub fx_color: [f32; 4], // exposure, contrast, saturation, vignette
    pub fx_geom: [f32; 4],  // zoom, tilt_x, pre_rot_mode, playing
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    LiveTimeline = 0,
    IdleShell = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct FxParams {
    pub exposure: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub zoom: f32,
    pub tilt_x: f32,
}

impl Default for FxParams {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            zoom: 1.0,
            tilt_x: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TimelineClip {
    pub id: u32,
    pub track: usize,
    pub start_sec: f32,
    pub duration_sec: f32,
    pub trim_in_sec: f32,
    pub color: [f32; 4],
    pub style: f32,
    pub seed: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragMode {
    None,
    Scrub,
    MoveClip(u32),
    TrimLeft(u32),
    TrimRight(u32),
}

struct EditorDoc {
    clips: Vec<TimelineClip>,
    undo_stack: Vec<Vec<TimelineClip>>,
    next_id: u32,
    selected_id: Option<u32>,
    active_video_clip_id: Option<u32>,
    active_tool: u32, // 0=CUT, 1=FX, 2=3D, 3=LUT, 4=AUD
    timeline_len_sec: f32,
    playhead_sec: f32,
    zoom: f32,
    playing: bool,
    fx: FxParams,
    drag: DragMode,
    drag_start_x: f32,
    drag_orig_start: f32,
    drag_orig_dur: f32,
    drag_orig_trim_in: f32,
    pinch_start_dist: f32,
    pinch_start_zoom: f32,
}

impl EditorDoc {
    /// Clean real-editor state: 0 dummy clips, paused until real media is imported.
    fn empty_project() -> Self {
        Self {
            clips: Vec::new(),
            undo_stack: Vec::new(),
            next_id: 1,
            selected_id: None,
            active_video_clip_id: None,
            active_tool: 0,
            timeline_len_sec: 15.0,
            playhead_sec: 0.0,
            zoom: 1.0,
            playing: false,
            fx: FxParams::default(),
            drag: DragMode::None,
            drag_start_x: 0.0,
            drag_orig_start: 0.0,
            drag_orig_dur: 0.0,
            drag_orig_trim_in: 0.0,
            pinch_start_dist: 0.0,
            pinch_start_zoom: 1.0,
        }
    }

    fn push_undo(&mut self) {
        if self.undo_stack.len() >= 24 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.clips.clone());
    }

    fn active_clip_under_playhead(&self) -> Option<&TimelineClip> {
        let ph = self.playhead_sec;
        // Prefer active imported video clip (or any split segment on V1/V2 under playhead)
        for trk in [0usize, 1usize] {
            for c in &self.clips {
                if c.track == trk && ph >= c.start_sec && ph <= c.start_sec + c.duration_sec {
                    return Some(c);
                }
            }
        }
        None
    }

    fn recalc_timeline_len(&mut self) {
        let max_end = self
            .clips
            .iter()
            .map(|c| c.start_sec + c.duration_sec)
            .fold(0.0f32, f32::max);
        self.timeline_len_sec = if max_end > 0.5 { max_end } else { 15.0 };
        if self.playhead_sec > self.timeline_len_sec {
            self.playhead_sec = 0.0;
        }
    }
}

pub struct TimelineState {
    pub mode: AtomicU32,
    pub dirty: Arc<AtomicBool>,
    pub last_width: AtomicU32,
    pub last_height: AtomicU32,
    video_player: OnceLock<Arc<VideoPlayer>>,
    doc: Mutex<EditorDoc>,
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
            dirty: Arc::new(AtomicBool::new(true)),
            last_width: AtomicU32::new(2293),
            last_height: AtomicU32::new(1080),
            video_player: OnceLock::new(),
            doc: Mutex::new(EditorDoc::empty_project()),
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

    pub fn is_actively_rendering(&self) -> bool {
        if self.get_mode() == EngineMode::IdleShell {
            return false;
        }
        if let Ok(g) = self.doc.lock() {
            g.playing || g.drag != DragMode::None
        } else {
            false
        }
    }

    pub fn advance_playback(&self, dt_sec: f32) {
        if let Ok(mut g) = self.doc.lock() {
            if g.playing && g.drag == DragMode::None && self.get_mode() == EngineMode::LiveTimeline {
                if g.clips.is_empty() {
                    g.playing = false;
                    return;
                }
                g.playhead_sec += dt_sec;
                if g.playhead_sec > g.timeline_len_sec {
                    g.playhead_sec = 0.0;
                }
            }
        }
    }

    pub fn push_constants(
        &self,
        width: f32,
        height: f32,
        time_sec: f32,
        rot_mode: u32,
    ) -> UiPushConstants {
        if let Ok(g) = self.doc.lock() {
            let norm_ph = (g.playhead_sec / g.timeline_len_sec.max(1.0)).clamp(0.0, 1.0);
            UiPushConstants {
                viewport: [width, height],
                time_sec,
                playhead: norm_ph,
                fx_color: [g.fx.exposure, g.fx.contrast, g.fx.saturation, g.fx.vignette],
                fx_geom: [
                    g.fx.zoom,
                    g.fx.tilt_x,
                    rot_mode as f32,
                    if g.playing { 1.0 } else { 0.0 },
                ],
            }
        } else {
            UiPushConstants {
                viewport: [width, height],
                time_sec,
                playhead: 0.0,
                fx_color: [0.0, 1.0, 1.0, 0.0],
                fx_geom: [1.0, 0.0, rot_mode as f32, 0.0],
            }
        }
    }

    pub fn format_status_bar(&self) -> String {
        if let Ok(g) = self.doc.lock() {
            let ph = g.playhead_sec;
            let mins = (ph / 60.0) as u32;
            let secs = ph % 60.0;
            let state = if g.playing { ">" } else { "||" };
            let sel = g
                .selected_id
                .map(|id| format!("#{id}"))
                .unwrap_or_else(|| "EMPTY".to_string());
            let vid_tag = self
                .video_player
                .get()
                .map(|p| {
                    let s = p.stats();
                    if s.active {
                        let m = if s.is_sw_decoder { "SW" } else { "HW" };
                        format!("VID:{:.1}fps({m})", s.video_fps)
                    } else {
                        "NO-MEDIA".to_string()
                    }
                })
                .unwrap_or_else(|| "NO-MEDIA".to_string());
            format!("{state} {mins:02}:{secs:05.2} {vid_tag} C:{} {sel} {:.1}x", g.clips.len(), g.zoom)
        } else {
            "MAGMA".to_string()
        }
    }

    pub fn add_imported_clip(
        &self,
        name: &str,
        duration_sec: f32,
        width: u32,
        height: u32,
    ) -> String {
        let mut msg = String::new();
        if let Ok(mut g) = self.doc.lock() {
            g.push_undo();
            let id = g.next_id;
            g.next_id += 1;
            let dur = duration_sec.clamp(0.5, 3600.0);
            let start = g
                .clips
                .iter()
                .filter(|c| c.track == 1)
                .map(|c| c.start_sec + c.duration_sec)
                .fold(0.0f32, f32::max);

            g.clips.push(TimelineClip {
                id,
                track: 1,
                start_sec: start,
                duration_sec: dur,
                trim_in_sec: 0.0,
                color: [0.88, 0.34, 0.12, 1.0],
                style: 3.0,
                seed: id as f32,
            });
            g.selected_id = Some(id);
            g.active_video_clip_id = Some(id);
            g.recalc_timeline_len();
            g.playhead_sec = start;
            g.playing = true;
            msg = format!("Loaded #{id} '{name}' ({width}x{height}, {dur:.1}s) -> V1 @ {start:.1}s");
        }
        self.dirty.store(true, Ordering::Release);
        msg
    }

    pub fn ensure_video_player(&self, little_core_id: usize) -> Arc<VideoPlayer> {
        Arc::clone(
            self.video_player
                .get_or_init(|| Arc::new(VideoPlayer::spawn(little_core_id, Arc::clone(&self.dirty)))),
        )
    }

    pub fn attach_video_fd(&self, fd: i32, name: &str) {
        let player = self.ensure_video_player(0);
        if let Err(e) = player.load_fd(fd, name.to_string()) {
            klog::log(KLevel::Err, "VPU", &format!("attach_video_fd failed: {e}"));
        }
    }

    pub fn sync_video_and_get_frame(&self) -> Option<Arc<DecodedVideoFrame>> {
        let player = self.video_player.get()?;
        let (src_sec_opt, playing, scrubbing) = if let Ok(g) = self.doc.lock() {
            if let Some(c) = g.active_clip_under_playhead() {
                let local = (g.playhead_sec - c.start_sec).max(0.0) + c.trim_in_sec;
                (Some(local), g.playing, g.drag == DragMode::Scrub)
            } else {
                (None, false, false)
            }
        } else {
            (None, false, false)
        };

        let src_sec = src_sec_opt?;
        player.sync_source_time(src_sec, playing, scrubbing);
        player.latest_frame()
    }

    pub fn preview_rect(&self, width: f32, height: f32) -> [f32; 4] {
        let pad = (height * 0.012).clamp(8.0, 16.0);
        let top_reserved = height * 0.085;
        let tl_top = height * 0.56;
        let rail_w = width * 0.062;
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
        [cx, cy, cw, ch]
    }

    pub fn editor_action(&self, action_id: i32, value: f32) -> String {
        let mut msg = String::new();
        let mut should_unload = false;
        if let Ok(mut g) = self.doc.lock() {
            match action_id {
                1 => {
                    if g.clips.is_empty() {
                        msg = "Import a video first (+IMP)".into();
                    } else {
                        g.playing = !g.playing;
                        msg = if g.playing { "PLAY".into() } else { "PAUSE".into() };
                        klog::log(KLevel::Info, "EDITOR", &format!("Transport -> {msg}"));
                    }
                }
                2 => {
                    if let Some(sel_id) = g.selected_id {
                        if let Some(pos) = g.clips.iter().position(|c| c.id == sel_id) {
                            let c = g.clips[pos].clone();
                            let ph = g.playhead_sec;
                            if ph > c.start_sec + 0.25 && ph < c.start_sec + c.duration_sec - 0.25 {
                                g.push_undo();
                                let left_dur = ph - c.start_sec;
                                let right_dur = c.duration_sec - left_dur;
                                g.clips[pos].duration_sec = left_dur;
                                let new_id = g.next_id;
                                g.next_id += 1;
                                g.clips.push(TimelineClip {
                                    id: new_id,
                                    track: c.track,
                                    start_sec: ph,
                                    duration_sec: right_dur,
                                    trim_in_sec: c.trim_in_sec + left_dur,
                                    color: c.color,
                                    style: c.style,
                                    seed: c.seed + 0.5,
                                });
                                g.selected_id = Some(new_id);
                                msg = format!("Split #{sel_id} @ {ph:.2}s -> #{new_id}");
                                klog::log(KLevel::Info, "EDITOR", &msg);
                            } else {
                                msg = "Move playhead inside selected clip to SPLIT".into();
                            }
                        }
                    }
                }
                3 => {
                    if let Some(sel_id) = g.selected_id {
                        if let Some(pos) = g.clips.iter().position(|c| c.id == sel_id) {
                            g.push_undo();
                            g.clips.remove(pos);
                            g.selected_id = g.clips.first().map(|c| c.id);
                            if g.clips.is_empty() {
                                g.active_video_clip_id = None;
                                g.playing = false;
                                should_unload = true;
                            }
                            g.recalc_timeline_len();
                            msg = format!("Deleted clip #{sel_id}");
                            klog::log(KLevel::Info, "EDITOR", &msg);
                        }
                    }
                }
                4 => {
                    if let Some(prev) = g.undo_stack.pop() {
                        g.clips = prev;
                        g.selected_id = g.clips.first().map(|c| c.id);
                        g.recalc_timeline_len();
                        msg = "Undo applied".into();
                        klog::log(KLevel::Info, "EDITOR", &msg);
                    } else {
                        msg = "Undo stack empty".into();
                    }
                }
                5 => {
                    g.active_tool = (value as u32).min(4);
                    msg = format!("Tool={}", g.active_tool);
                }
                6 => g.fx.exposure = value.clamp(-1.0, 1.0),
                7 => g.fx.contrast = value.clamp(0.5, 2.0),
                8 => g.fx.saturation = value.clamp(0.0, 2.0),
                9 => g.fx.vignette = value.clamp(0.0, 1.0),
                10 => g.fx.zoom = value.clamp(0.5, 2.5),
                11 => g.fx.tilt_x = value.clamp(-0.6, 0.6),
                12 => {
                    g.fx = FxParams::default();
                    msg = "FX & 3D reset".into();
                    klog::log(KLevel::Info, "FX", &msg);
                }
                13 => {
                    g.zoom = (g.zoom * value).clamp(0.5, 5.0);
                    msg = format!("Zoom {:.2}x", g.zoom);
                }
                14 => {
                    g.playing = false;
                    g.playhead_sec = (g.playhead_sec + value).clamp(0.0, g.timeline_len_sec);
                    msg = format!("Seek {:.2}s", g.playhead_sec);
                }
                _ => {}
            }
        }
        if should_unload {
            if let Some(p) = self.video_player.get() {
                p.unload();
            }
        }
        self.dirty.store(true, Ordering::Release);
        msg
    }

    pub fn on_touch(&self, action: i32, x: f32, y: f32, x2: f32, y2: f32, pointer_count: i32) {
        let w = self.last_width.load(Ordering::Relaxed).max(1) as f32;
        let h = self.last_height.load(Ordering::Relaxed).max(1) as f32;

        let pad = (h * 0.012).clamp(8.0, 16.0);
        let top_reserved = h * 0.085;
        let tl_top = h * 0.56;
        let tl_h = (h - tl_top - pad).max(80.0);
        let ruler_h = (tl_h * 0.14).clamp(22.0, 34.0);
        let track_left = w * 0.085;
        let track_right = w - pad - 6.0;
        let track_w = (track_right - track_left).max(100.0);
        let tracks_y0 = tl_top + ruler_h + 8.0;
        let track_gap = 6.0;
        let row_h = ((tl_h - ruler_h - 16.0 - track_gap * 3.0) / 4.0).max(20.0);
        let rail_w = w * 0.062;

        if let Ok(mut g) = self.doc.lock() {
            if pointer_count >= 2 && y >= tl_top {
                let dist = ((x2 - x).hypot(y2 - y)).max(10.0);
                if g.pinch_start_dist <= 1.0 {
                    g.pinch_start_dist = dist;
                    g.pinch_start_zoom = g.zoom;
                } else {
                    g.zoom = (g.pinch_start_zoom * (dist / g.pinch_start_dist)).clamp(0.5, 5.0);
                }
                g.drag = DragMode::None;
                self.dirty.store(true, Ordering::Release);
                return;
            } else {
                g.pinch_start_dist = 0.0;
            }

            let visible_sec = (g.timeline_len_sec / g.zoom).max(2.0);
            let px_to_sec = visible_sec / track_w;

            match action {
                0 => {
                    if x >= pad && x <= pad + rail_w && y >= top_reserved + pad && y < tl_top {
                        let rail_h = (tl_top - top_reserved - pad * 2.0).max(40.0);
                        let rel = ((y - (top_reserved + pad)) / rail_h).clamp(0.0, 0.99);
                        g.active_tool = (rel * 5.0) as u32;
                        let names = ["CUT", "FX", "3D", "LUT", "AUD"];
                        klog::log(
                            KLevel::Info,
                            "TOOL",
                            &format!("Active tool: {}", names[g.active_tool as usize]),
                        );
                    } else if y >= tl_top && y <= tl_top + ruler_h + 8.0 && x >= track_left {
                        g.drag = DragMode::Scrub;
                        g.playhead_sec = ((x - track_left) * px_to_sec).clamp(0.0, g.timeline_len_sec);
                    } else if y > tracks_y0 && x >= track_left {
                        let row = ((y - tracks_y0) / (row_h + track_gap)) as usize;
                        let mut hit = None;
                        if row < 4 {
                            for c in &g.clips {
                                if c.track != row {
                                    continue;
                                }
                                let cx = track_left + (c.start_sec / visible_sec) * track_w;
                                let cw = (c.duration_sec / visible_sec) * track_w;
                                if x >= cx - 10.0 && x <= cx + cw + 10.0 {
                                    let mode = if (x - cx).abs() <= 22.0 {
                                        DragMode::TrimLeft(c.id)
                                    } else if (x - (cx + cw)).abs() <= 22.0 {
                                        DragMode::TrimRight(c.id)
                                    } else {
                                        DragMode::MoveClip(c.id)
                                    };
                                    hit = Some((c.id, c.start_sec, c.duration_sec, c.trim_in_sec, mode));
                                    break;
                                }
                            }
                        }
                        if let Some((id, orig_s, orig_d, orig_trim, mode)) = hit {
                            g.selected_id = Some(id);
                            g.drag = mode;
                            g.drag_start_x = x;
                            g.drag_orig_start = orig_s;
                            g.drag_orig_dur = orig_d;
                            g.drag_orig_trim_in = orig_trim;
                            g.push_undo();
                        } else {
                            g.drag = DragMode::Scrub;
                            g.playhead_sec = ((x - track_left) * px_to_sec).clamp(0.0, g.timeline_len_sec);
                        }
                    } else if y >= top_reserved && y < tl_top && x > pad + rail_w && x < w - pad - rail_w {
                        if !g.clips.is_empty() {
                            g.playing = !g.playing;
                        }
                    }
                }
                2 => {
                    let dx_sec = (x - g.drag_start_x) * px_to_sec;
                    let orig_start = g.drag_orig_start;
                    let orig_dur = g.drag_orig_dur;
                    let orig_trim = g.drag_orig_trim_in;
                    let tl_len = g.timeline_len_sec;
                    match g.drag {
                        DragMode::Scrub => {
                            g.playhead_sec = ((x - track_left) * px_to_sec).clamp(0.0, tl_len);
                        }
                        DragMode::MoveClip(id) => {
                            if let Some(c) = g.clips.iter_mut().find(|c| c.id == id) {
                                c.start_sec = (orig_start + dx_sec).clamp(0.0, (tl_len - 0.5).max(0.0));
                            }
                        }
                        DragMode::TrimLeft(id) => {
                            if let Some(c) = g.clips.iter_mut().find(|c| c.id == id) {
                                let max_shift = (orig_dur - 0.4).max(0.0);
                                let min_shift = -orig_start.min(orig_trim);
                                let shift = dx_sec.clamp(min_shift, max_shift);
                                c.start_sec = orig_start + shift;
                                c.duration_sec = (orig_dur - shift).max(0.4);
                                c.trim_in_sec = (orig_trim + shift).max(0.0);
                            }
                        }
                        DragMode::TrimRight(id) => {
                            if let Some(c) = g.clips.iter_mut().find(|c| c.id == id) {
                                c.duration_sec = (orig_dur + dx_sec).clamp(0.4, tl_len.max(orig_dur));
                            }
                        }
                        DragMode::None => {}
                    }
                }
                1 | 3 => {
                    g.drag = DragMode::None;
                }
                _ => {}
            }
        }
        self.dirty.store(true, Ordering::Release);
    }

    pub fn build_quads(&self, width: f32, height: f32, out: &mut [UiQuad]) -> u32 {
        self.last_width.store(width as u32, Ordering::Relaxed);
        self.last_height.store(height as u32, Ordering::Relaxed);

        let Ok(g) = self.doc.lock() else {
            return 0;
        };

        let mut n = 0usize;
        let mut push = |q: UiQuad| {
            if n < out.len() {
                out[n] = q;
                n += 1;
            }
        };

        let pad = (height * 0.012).clamp(8.0, 16.0);
        let top_reserved = height * 0.085;
        let tl_top = height * 0.56;

        // 1. Left Tool Rail (CUT, FX, 3D, LUT, AUD)
        let rail_w = width * 0.062;
        let rail_h = (tl_top - top_reserved - pad * 2.0).max(40.0);
        push(UiQuad {
            rect: [pad, top_reserved + pad, rail_w, rail_h],
            color: [0.08, 0.08, 0.09, 1.0],
            border: [0.22, 0.16, 0.15, 0.9],
            params: [10.0, 1.5, 0.0, 0.0],
        });
        let tool_labels: [f32; 5] = [5.0, 3.0, 6.0, 7.0, 8.0];
        let btn_gap = 6.0;
        let btn_h = ((rail_h - 16.0 - btn_gap * 4.0) / 5.0).max(16.0);
        for i in 0..5u32 {
            let by = top_reserved + pad + 8.0 + (i as f32) * (btn_h + btn_gap);
            let active = i == g.active_tool;
            push(UiQuad {
                rect: [pad + 7.0, by, rail_w - 14.0, btn_h],
                color: if active {
                    [0.86, 0.30, 0.11, 1.0]
                } else {
                    [0.14, 0.13, 0.15, 1.0]
                },
                border: if active {
                    [1.0, 0.72, 0.45, 0.95]
                } else {
                    [0.30, 0.23, 0.21, 0.7]
                },
                params: [7.0, 1.4, 5.0, tool_labels[i as usize]],
            });
        }

        // 2. Center 16:9 Real Video Monitor Backdrop (Clean Matte Studio — ZERO Dummy Blobs)
        let [cx, cy, cw, ch] = self.preview_rect(width, height);
        push(UiQuad {
            rect: [cx - 3.0, cy - 3.0, cw + 6.0, ch + 6.0],
            color: [0.03, 0.03, 0.038, 1.0],
            border: if g.playing {
                [0.95, 0.38, 0.14, 0.95]
            } else if !g.clips.is_empty() {
                [0.45, 0.45, 0.50, 0.85]
            } else {
                [0.20, 0.18, 0.20, 0.75]
            },
            params: [10.0, 2.0, 0.0, 0.0],
        });
        push(UiQuad {
            rect: [cx, cy, cw, ch],
            color: [0.015, 0.015, 0.02, 1.0],
            border: [0.12, 0.12, 0.14, 0.4],
            params: [7.0, 1.0, 0.0, 0.0],
        });

        // 3. Right Live FX Meter Panel
        let insp_x = width - pad - rail_w;
        push(UiQuad {
            rect: [insp_x, top_reserved + pad, rail_w, rail_h],
            color: [0.08, 0.08, 0.09, 1.0],
            border: [0.22, 0.16, 0.15, 0.9],
            params: [10.0, 1.5, 0.0, 0.0],
        });
        let meters = [
            (g.fx.exposure + 1.0) * 0.5,
            (g.fx.contrast - 0.5) / 1.5,
            g.fx.saturation * 0.5,
            g.fx.vignette,
            (g.fx.zoom - 0.5) / 2.0,
            (g.fx.tilt_x + 0.6) / 1.2,
        ];
        let m_gap = 6.0;
        let m_h = ((rail_h - 18.0 - m_gap * 5.0) / 6.0).max(10.0);
        for (i, val) in meters.iter().enumerate() {
            let my = top_reserved + pad + 9.0 + (i as f32) * (m_h + m_gap);
            let bar_w = (rail_w - 14.0).max(10.0);
            push(UiQuad {
                rect: [insp_x + 7.0, my, bar_w, m_h],
                color: [0.14, 0.13, 0.15, 1.0],
                border: [0.25, 0.20, 0.20, 0.6],
                params: [4.0, 1.0, 0.0, 0.0],
            });
            push(UiQuad {
                rect: [insp_x + 7.0, my, (bar_w * val.clamp(0.05, 1.0)).max(4.0), m_h],
                color: [0.92, 0.38, 0.14, 1.0],
                border: [0.0, 0.0, 0.0, 0.0],
                params: [4.0, 0.0, 0.0, 0.0],
            });
        }

        // 4. Bottom Multi-Track Pro Timeline Dock
        let tl_h = (height - tl_top - pad).max(80.0);
        push(UiQuad {
            rect: [pad, tl_top, width - pad * 2.0, tl_h],
            color: [0.065, 0.065, 0.075, 1.0],
            border: [0.24, 0.18, 0.17, 0.95],
            params: [12.0, 1.5, 0.0, 0.0],
        });

        let track_left = width * 0.085;
        let track_right = width - pad - 6.0;
        let track_w = (track_right - track_left).max(100.0);
        let ruler_h = (tl_h * 0.14).clamp(22.0, 34.0);
        let visible_sec = (g.timeline_len_sec / g.zoom).max(2.0);

        push(UiQuad {
            rect: [track_left, tl_top + 4.0, track_w, ruler_h],
            color: [0.10, 0.10, 0.115, 1.0],
            border: [0.20, 0.19, 0.21, 0.85],
            params: [5.0, 1.0, 0.0, 0.0],
        });
        let ticks = 30;
        for t in 0..=ticks {
            let tx = track_left + (t as f32 / ticks as f32) * track_w;
            let major = t % 5 == 0;
            let th = if major { ruler_h * 0.58 } else { ruler_h * 0.28 };
            push(UiQuad {
                rect: [tx, tl_top + 4.0 + ruler_h - th, 2.0, th],
                color: if major {
                    [0.82, 0.72, 0.65, 0.92]
                } else {
                    [0.36, 0.34, 0.36, 0.70]
                },
                border: [0.0, 0.0, 0.0, 0.0],
                params: [1.0, 0.0, 0.0, 0.0],
            });
        }

        // 4 Labeled Track Headers (V2, V1, FX, A1)
        let tracks_y0 = tl_top + ruler_h + 8.0;
        let track_gap = 6.0;
        let row_h = ((tl_h - ruler_h - 16.0 - track_gap * 3.0) / 4.0).max(20.0);
        let header_w = (track_left - pad - 10.0).max(24.0);
        let track_accents: [[f32; 4]; 4] = [
            [0.32, 0.58, 0.98, 0.95],
            [0.95, 0.38, 0.14, 0.95],
            [0.74, 0.34, 0.96, 0.95],
            [0.16, 0.72, 0.52, 0.95],
        ];
        let track_labels: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

        for row in 0..4 {
            let ry = tracks_y0 + (row as f32) * (row_h + track_gap);
            push(UiQuad {
                rect: [pad + 6.0, ry, header_w, row_h],
                color: [0.12, 0.115, 0.13, 1.0],
                border: track_accents[row],
                params: [6.0, 1.6, 5.0, track_labels[row]],
            });
            push(UiQuad {
                rect: [track_left, ry, track_w, row_h],
                color: [0.095, 0.095, 0.105, 1.0],
                border: [0.17, 0.17, 0.19, 0.65],
                params: [6.0, 1.0, 0.0, 0.0],
            });
        }

        // Render ONLY Real User Clips
        for c in &g.clips {
            if c.track >= 4 {
                continue;
            }
            let x0 = track_left + (c.start_sec / visible_sec) * track_w;
            let x1 = track_left + ((c.start_sec + c.duration_sec) / visible_sec) * track_w;
            if x1 < track_left || x0 > track_right {
                continue;
            }
            let cx = x0.max(track_left);
            let cw = (x1.min(track_right) - cx).max(12.0);
            let ry = tracks_y0 + (c.track as f32) * (row_h + track_gap) + 3.0;
            let ch = (row_h - 6.0).max(12.0);
            let selected = g.selected_id == Some(c.id);

            push(UiQuad {
                rect: [cx, ry, cw, ch],
                color: c.color,
                border: if selected {
                    [1.0, 0.88, 0.35, 1.0]
                } else {
                    [0.95, 0.88, 0.82, 0.38]
                },
                params: [6.0, if selected { 2.6 } else { 1.1 }, c.style, c.seed],
            });

            let h_col = if selected {
                [1.0, 0.90, 0.35, 0.98]
            } else {
                [1.0, 0.92, 0.86, 0.60]
            };
            push(UiQuad {
                rect: [cx + 2.0, ry + 4.0, 5.0, (ch - 8.0).max(4.0)],
                color: h_col,
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
            push(UiQuad {
                rect: [cx + cw - 7.0, ry + 4.0, 5.0, (ch - 8.0).max(4.0)],
                color: h_col,
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
        }

        // 5. Glowing Playhead Needle
        let ph_x = (track_left + (g.playhead_sec / visible_sec) * track_w).clamp(track_left, track_right);
        let ph_col = if g.drag == DragMode::Scrub {
            [1.0, 0.86, 0.25, 1.0]
        } else {
            [1.0, 0.36, 0.14, 1.0]
        };
        push(UiQuad {
            rect: [ph_x - 8.0, tl_top + 2.0, 16.0, ruler_h + 4.0],
            color: ph_col,
            border: [1.0, 0.96, 0.90, 0.95],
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
