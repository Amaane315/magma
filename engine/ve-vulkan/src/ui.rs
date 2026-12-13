use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use ve_diag::{KLevel, klog};
use ve_media::{AudioPlayer, AudioStats, DecodedVideoFrame, VideoPlayer, VpuStats};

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
    pub fx_color: [f32; 4],
    pub fx_geom: [f32; 4],
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    LiveTimeline = 0,
    IdleShell = 1,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StudioPage {
    Media = 0,
    Edit = 1,
    Color = 2,
    Fx3D = 3,
    Audio = 4,
    Deliver = 5,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrackKind {
    Video,
    Fx,
    Audio,
}

#[derive(Clone, Debug)]
pub struct TrackDef {
    pub id: u32,
    pub kind: TrackKind,
    pub index: u32,
    pub muted: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct FxParams {
    pub exposure: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub sharpness: f32,
    pub temp: f32,
    pub lut_id: u32,
    pub zoom: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub rot_rad: f32,
    pub uv_mode: u32, // 0=AUTO, 1=FORCE_ON, 2=FORCE_OFF
    pub audio_gain: f32,
    pub audio_muted: bool,
}

impl Default for FxParams {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            sharpness: 0.30,
            temp: 0.0,
            lut_id: 0,
            zoom: 1.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            pan_x: 0.0,
            pan_y: 0.0,
            rot_rad: 0.0,
            uv_mode: 0,
            audio_gain: 1.0,
            audio_muted: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TimelineClip {
    pub id: u32,
    pub track_id: u32,
    pub name: String,
    pub start_sec: f32,
    pub duration_sec: f32,
    pub trim_in_sec: f32,
    pub width: u32,
    pub height: u32,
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
    page: StudioPage,
    tracks: Vec<TrackDef>,
    next_track_id: u32,
    clips: Vec<TimelineClip>,
    undo_stack: Vec<Vec<TimelineClip>>,
    redo_stack: Vec<Vec<TimelineClip>>,
    next_id: u32,
    selected_id: Option<u32>,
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
    cache_dir: Option<String>,
}

impl EditorDoc {
    fn empty_project() -> Self {
        Self {
            page: StudioPage::Edit,
            tracks: vec![
                TrackDef {
                    id: 1,
                    kind: TrackKind::Video,
                    index: 1,
                    muted: false,
                },
                TrackDef {
                    id: 2,
                    kind: TrackKind::Audio,
                    index: 1,
                    muted: false,
                },
            ],
            next_track_id: 3,
            clips: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            next_id: 1,
            selected_id: None,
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
            cache_dir: None,
        }
    }

    fn push_undo(&mut self) {
        if self.undo_stack.len() >= 24 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.clips.clone());
        self.redo_stack.clear();
    }

    fn active_video_clip_under_playhead(&self) -> Option<&TimelineClip> {
        let ph = self.playhead_sec;
        for trk in &self.tracks {
            if trk.kind != TrackKind::Video || trk.muted {
                continue;
            }
            for c in &self.clips {
                if c.track_id == trk.id && ph >= c.start_sec && ph <= c.start_sec + c.duration_sec {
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

    fn add_track(&mut self, kind: TrackKind) -> String {
        if self.tracks.len() >= 10 {
            return "Max 10 tracks reached".to_string();
        }
        let next_num = self
            .tracks
            .iter()
            .filter(|t| t.kind == kind)
            .map(|t| t.index)
            .max()
            .unwrap_or(0)
            + 1;
        let id = self.next_track_id;
        self.next_track_id += 1;
        let t = TrackDef {
            id,
            kind,
            index: next_num,
            muted: false,
        };
        let label = match kind {
            TrackKind::Video => {
                self.tracks.insert(0, t);
                format!("Added Track V{next_num}")
            }
            TrackKind::Fx => {
                let pos = self
                    .tracks
                    .iter()
                    .position(|x| x.kind == TrackKind::Audio)
                    .unwrap_or(self.tracks.len());
                self.tracks.insert(pos, t);
                format!("Added Track FX{next_num}")
            }
            TrackKind::Audio => {
                self.tracks.push(t);
                format!("Added Track A{next_num}")
            }
        };
        klog::log(KLevel::Info, "TRACK", &label);
        label
    }
}

pub struct TimelineState {
    pub mode: AtomicU32,
    pub dirty: Arc<AtomicBool>,
    pub last_width: AtomicU32,
    pub last_height: AtomicU32,
    video_player: OnceLock<Arc<VideoPlayer>>,
    audio_player: OnceLock<Arc<AudioPlayer>>,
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
            audio_player: OnceLock::new(),
            doc: Mutex::new(EditorDoc::empty_project()),
        }
    }

    pub fn set_cache_dir(&self, dir: String) {
        if let Ok(mut g) = self.doc.lock() {
            g.cache_dir = Some(dir);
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

    pub fn is_proxy_building(&self) -> bool {
        self.video_player
            .get()
            .map(|p| {
                let s = p.stats();
                s.proxy_pct <= 100 && !s.proxy_partial_ready
            })
            .unwrap_or(false)
    }

    pub fn is_actively_rendering(&self) -> bool {
        if self.get_mode() == EngineMode::IdleShell {
            return false;
        }
        // iOS Thermal Guard: pause 60Hz render burn while 4K Turbo Proxy builds!
        if self.is_proxy_building() {
            return false;
        }
        if let Ok(g) = self.doc.lock() {
            g.playing || g.drag != DragMode::None
        } else {
            false
        }
    }

    pub fn advance_playback(&self, dt_sec: f32) {
        if self.is_proxy_building() {
            return;
        }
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

    pub fn fx_snapshot(&self) -> FxParams {
        self.doc.lock().map(|g| g.fx).unwrap_or_default()
    }

    pub fn vpu_stats(&self) -> VpuStats {
        self.video_player
            .get()
            .map(|p| p.stats())
            .unwrap_or(VpuStats {
                proxy_pct: 255,
                ..VpuStats::default()
            })
    }

    pub fn audio_stats(&self) -> AudioStats {
        self.audio_player
            .get()
            .map(|a| a.stats())
            .unwrap_or_default()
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
            let secs_i = (ph % 60.0) as u32;
            let tot_m = (g.timeline_len_sec / 60.0) as u32;
            let tot_s = (g.timeline_len_sec % 60.0) as u32;
            let state = if g.playing { ">" } else { "||" };
            let page_tag = match g.page {
                StudioPage::Media => "MEDIA",
                StudioPage::Edit => "EDIT",
                StudioPage::Color => "COLOR",
                StudioPage::Fx3D => "3D/FX",
                StudioPage::Audio => "AUDIO",
                StudioPage::Deliver => "DELIV",
            };
            let vid_tag = self
                .video_player
                .get()
                .map(|p| {
                    let s = p.stats();
                    if s.proxy_pct <= 100 && s.proxy_partial_ready {
                        format!("VID:{:.0}fps(CHUNK0) BG:{}%", s.video_fps, s.proxy_pct)
                    } else if s.proxy_pct <= 100 {
                        format!("CHUNK0-PROXY:{}%", s.proxy_pct)
                    } else if s.active {
                        let m = if s.is_proxy {
                            "PROXY-HW"
                        } else if s.is_sw_decoder {
                            "SW"
                        } else {
                            "HW"
                        };
                        if g.playing {
                            format!("VID:{:.0}fps({m})", s.video_fps)
                        } else {
                            format!("PAUSED({m})")
                        }
                    } else {
                        "NO-MEDIA".to_string()
                    }
                })
                .unwrap_or_else(|| "NO-MEDIA".to_string());
            let aud = self.audio_stats();
            let aud_tag = if aud.active {
                if g.fx.audio_muted { "AUD:M" } else { "AUD:ON" }
            } else {
                "AUD:-"
            };
            format!(
                "[{page_tag}] {state} {mins:02}:{secs_i:02}/{tot_m:02}:{tot_s:02} | {vid_tag} {aud_tag} | T:{} C:{}",
                g.tracks.len(),
                g.clips.len()
            )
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
            let v1_id = g
                .tracks
                .iter()
                .rev()
                .find(|t| t.kind == TrackKind::Video)
                .map(|t| t.id)
                .unwrap_or(1);
            let start = g
                .clips
                .iter()
                .filter(|c| c.track_id == v1_id)
                .map(|c| c.start_sec + c.duration_sec)
                .fold(0.0f32, f32::max);

            g.clips.push(TimelineClip {
                id,
                track_id: v1_id,
                name: name.to_string(),
                start_sec: start,
                duration_sec: dur,
                trim_in_sec: 0.0,
                width,
                height,
                color: [0.88, 0.34, 0.12, 1.0],
                style: 3.0,
                seed: id as f32,
            });
            g.selected_id = Some(id);
            g.recalc_timeline_len();
            g.playhead_sec = start;
            g.playing = true;
            let pxy_note = if width.max(height) > 1920 {
                " [Turbo 540p HW Proxy Started]"
            } else {
                " [HW Zero-Copy + AAudio]"
            };
            msg = format!("Loaded #{id} '{name}' ({width}x{height}, {dur:.1}s){pxy_note}");
        }
        self.dirty.store(true, Ordering::Release);
        msg
    }

    pub fn ensure_audio_player(&self) -> Arc<AudioPlayer> {
        Arc::clone(self.audio_player.get_or_init(|| Arc::new(AudioPlayer::spawn())))
    }

    pub fn ensure_video_player(&self, little_core_id: usize) -> Arc<VideoPlayer> {
        let _ = self.ensure_audio_player();
        Arc::clone(
            self.video_player
                .get_or_init(|| Arc::new(VideoPlayer::spawn(little_core_id, Arc::clone(&self.dirty)))),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_video_fds(
        &self,
        video_fd: i32,
        audio_fd: i32,
        proxy_fd0: i32,
        proxy_fd1: i32,
        proxy_fd2: i32,
        name: &str,
        width: u32,
        height: u32,
    ) {
        let cache_dir = self.doc.lock().ok().and_then(|g| g.cache_dir.clone());
        let auto_proxy = width.max(height) > 1920;
        let player = self.ensure_video_player(0);
        if let Err(e) = player.load_fds(
            video_fd,
            proxy_fd0,
            proxy_fd1,
            proxy_fd2,
            name.to_string(),
            auto_proxy,
            cache_dir.as_deref(),
        ) {
            klog::log(KLevel::Err, "VPU", &format!("attach_video_fds failed: {e}"));
        }
        let afd = if audio_fd >= 0 { audio_fd } else { video_fd };
        self.ensure_audio_player().load_fd(afd, name.to_string());
    }

    pub fn attach_video_fd(&self, fd: i32, name: &str, width: u32, height: u32) {
        self.attach_video_fds(fd, fd, fd, -1, -1, name, width, height);
    }

    pub fn purge_tmp_proxies(&self) {
        if let Some(p) = self.video_player.get() {
            p.purge_tmp_proxies();
        }
    }

    pub fn sync_video_and_get_frame(&self) -> Option<Arc<DecodedVideoFrame>> {
        let pxy_busy = self.is_proxy_building();
        let (src_sec_opt, playing, scrubbing, gain, muted) = if let Ok(g) = self.doc.lock() {
            let a_trk_muted = g
                .tracks
                .iter()
                .filter(|t| t.kind == TrackKind::Audio)
                .all(|t| t.muted);
            let m = g.fx.audio_muted || a_trk_muted;
            if let Some(c) = g.active_video_clip_under_playhead() {
                let local = (g.playhead_sec - c.start_sec).max(0.0) + c.trim_in_sec;
                (Some(local), g.playing, g.drag == DragMode::Scrub, g.fx.audio_gain, m)
            } else {
                (None, false, false, g.fx.audio_gain, m)
            }
        } else {
            (None, false, false, 1.0, true)
        };

        if let Some(aud) = self.audio_player.get() {
            aud.sync_timeline(
                src_sec_opt.unwrap_or(0.0),
                playing && !scrubbing && !pxy_busy,
                src_sec_opt.is_some(),
                gain,
                muted,
            );
        }

        let player = self.video_player.get()?;
        let src_sec = src_sec_opt?;
        player.sync_source_time(src_sec, playing, scrubbing);
        player.latest_frame()
    }

    pub fn preview_rect(&self, width: f32, height: f32) -> [f32; 4] {
        let pad = (height * 0.012).clamp(8.0, 14.0);
        let top_reserved = height * 0.085;
        let tl_top = height * 0.51;
        let avail_h = (tl_top - top_reserved - pad * 2.0).max(80.0);
        let max_cw = (width - pad * 4.0).max(160.0);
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
                                    track_id: c.track_id,
                                    name: c.name,
                                    start_sec: ph,
                                    duration_sec: right_dur,
                                    trim_in_sec: c.trim_in_sec + left_dur,
                                    width: c.width,
                                    height: c.height,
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
                        if g.redo_stack.len() >= 24 {
                            g.redo_stack.remove(0);
                        }
                        let cur = core::mem::replace(&mut g.clips, prev);
                        g.redo_stack.push(cur);
                        g.selected_id = g.clips.first().map(|c| c.id);
                        g.recalc_timeline_len();
                        msg = format!("Undo (stack:{}/{})", g.undo_stack.len(), g.redo_stack.len());
                        klog::log(KLevel::Info, "EDITOR", &msg);
                    } else {
                        msg = "Undo stack empty".into();
                    }
                }
                31 => {
                    if let Some(next) = g.redo_stack.pop() {
                        if g.undo_stack.len() >= 24 {
                            g.undo_stack.remove(0);
                        }
                        let cur = core::mem::replace(&mut g.clips, next);
                        g.undo_stack.push(cur);
                        g.selected_id = g.clips.first().map(|c| c.id);
                        g.recalc_timeline_len();
                        msg = format!("Redo (stack:{}/{})", g.undo_stack.len(), g.redo_stack.len());
                        klog::log(KLevel::Info, "EDITOR", &msg);
                    } else {
                        msg = "Redo stack empty".into();
                    }
                }
                5 => {
                    g.page = match value as i32 {
                        0 => StudioPage::Media,
                        1 => StudioPage::Edit,
                        2 => StudioPage::Color,
                        3 => StudioPage::Fx3D,
                        4 => StudioPage::Audio,
                        5 => StudioPage::Deliver,
                        _ => StudioPage::Edit,
                    };
                    msg = format!("Page: {:?}", g.page);
                    klog::log(KLevel::Info, "PAGE", &msg);
                }
                6 => g.fx.exposure = value.clamp(-1.0, 1.0),
                7 => g.fx.contrast = value.clamp(0.5, 2.0),
                8 => g.fx.saturation = value.clamp(0.0, 2.0),
                9 => g.fx.vignette = value.clamp(0.0, 1.0),
                10 => g.fx.zoom = value.clamp(0.5, 2.5),
                11 => g.fx.tilt_x = value.clamp(-0.6, 0.6),
                12 => {
                    g.fx.exposure = 0.0;
                    g.fx.contrast = 1.0;
                    g.fx.saturation = 1.0;
                    g.fx.vignette = 0.0;
                    g.fx.sharpness = 0.30;
                    g.fx.temp = 0.0;
                    g.fx.lut_id = 0;
                    g.fx.uv_mode = 0;
                    msg = "Color, LUT & Chroma reset".into();
                    klog::log(KLevel::Info, "COLOR", &msg);
                }
                13 => {
                    g.zoom = (g.zoom * value).clamp(0.5, 6.0);
                    msg = format!("Timeline Zoom {:.2}x", g.zoom);
                }
                14 => {
                    g.playing = false;
                    if value <= -9000.0 {
                        g.playhead_sec = 0.0;
                    } else if value >= 9000.0 {
                        g.playhead_sec = g.timeline_len_sec;
                    } else {
                        g.playhead_sec = (g.playhead_sec + value).clamp(0.0, g.timeline_len_sec);
                    }
                    msg = format!("Seek {:.2}s", g.playhead_sec);
                }
                15 => {
                    let kind = match value as i32 {
                        0 => TrackKind::Video,
                        1 => TrackKind::Fx,
                        _ => TrackKind::Audio,
                    };
                    msg = g.add_track(kind);
                }
                16 => g.fx.sharpness = value.clamp(0.0, 1.0),
                17 => g.fx.temp = value.clamp(-1.0, 1.0),
                18 => {
                    g.fx.lut_id = (value as u32).min(5);
                    let names = ["REC.709", "CINEMA", "TEAL-ORG", "NOIR", "WARM", "VIBRANT"];
                    msg = format!("LUT -> {}", names[g.fx.lut_id as usize]);
                    klog::log(KLevel::Info, "COLOR", &msg);
                }
                19 => g.fx.tilt_y = value.clamp(-0.6, 0.6),
                20 => g.fx.pan_x = value.clamp(-0.5, 0.5),
                21 => g.fx.pan_y = value.clamp(-0.5, 0.5),
                22 => g.fx.rot_rad = value.clamp(-3.15, 3.15),
                23 => {
                    g.fx.zoom = 1.0;
                    g.fx.tilt_x = 0.0;
                    g.fx.tilt_y = 0.0;
                    g.fx.pan_x = 0.0;
                    g.fx.pan_y = 0.0;
                    g.fx.rot_rad = 0.0;
                    msg = "3D Transform reset".into();
                    klog::log(KLevel::Info, "3D/FX", &msg);
                }
                24 => {
                    g.fx.uv_mode = (g.fx.uv_mode + 1) % 3;
                    let lbl = ["AUTO", "FORCE-FIX", "OFF"][g.fx.uv_mode as usize];
                    msg = format!("Chroma UV-Swap: {lbl}");
                    klog::log(KLevel::Info, "COLOR", &msg);
                }
                26 => {
                    let visible = (g.timeline_len_sec / g.zoom).max(2.0);
                    let mut out = String::new();
                    for i in 0..=6 {
                        let t = (visible * i as f32) / 6.0;
                        let m = (t / 60.0) as u32;
                        let s = t % 60.0;
                        if i > 0 {
                            out.push('|');
                        }
                        out.push_str(&format!("{m:02}:{s:04.1}"));
                    }
                    return out;
                }
                27 => {
                    let vs = self.vpu_stats();
                    let aud = self.audio_stats();
                    let pxy = if vs.proxy_pct <= 100 {
                        format!("Building Turbo 540p HW Proxy: {}% (GPU-Idle Boost)", vs.proxy_pct)
                    } else if vs.is_proxy {
                        format!("540p Short-GOP HW Proxy ACTIVE ({:.1}fps)", vs.video_fps)
                    } else if vs.active {
                        format!("Direct Hardware VPU Zero-Copy ACTIVE ({:.1}fps)", vs.video_fps)
                    } else {
                        "No media loaded. Tap +IMPORT VIDEO.".to_string()
                    };
                    let aud_s = if aud.active {
                        format!(
                            "AAudio {}Hz {}ch | gain={:.0}% muted={} xruns={}",
                            aud.sample_rate,
                            aud.channels,
                            g.fx.audio_gain * 100.0,
                            g.fx.audio_muted,
                            aud.xruns
                        )
                    } else {
                        "AAudio IDLE (import video with audio track)".to_string()
                    };
                    let mut list = format!(
                        "VIDEO : {pxy}\nAUDIO : {aud_s}\nTIMELN: Tracks={} Clips={} Dur={:.2}s\n",
                        g.tracks.len(),
                        g.clips.len(),
                        g.timeline_len_sec
                    );
                    for c in &g.clips {
                        list.push_str(&format!(
                            "  #{} '{}' | {}x{} | {:.1}s..{:.1}s (in={:.1}s)\n",
                            c.id,
                            c.name,
                            c.width,
                            c.height,
                            c.start_sec,
                            c.start_sec + c.duration_sec,
                            c.trim_in_sec
                        ));
                    }
                    return list;
                }
                28 => {
                    if value < 0.0 {
                        g.fx.audio_muted = !g.fx.audio_muted;
                        msg = if g.fx.audio_muted { "Audio MUTED".into() } else { "Audio UNMUTED".into() };
                    } else {
                        g.fx.audio_gain = value.clamp(0.0, 2.0);
                        msg = format!("Master Gain {:.0}%", g.fx.audio_gain * 100.0);
                    }
                }
                29 => {
                    let ph = g.playhead_sec;
                    let m = (ph / 60.0) as u32;
                    let s = (ph % 60.0) as u32;
                    let sel_line = g
                        .selected_id
                        .and_then(|sid| g.clips.iter().find(|c| c.id == sid))
                        .map(|c| {
                            format!(
                                "CLIP #{}\n{}x{}\nIN :{:.1}s\nDUR:{:.1}s",
                                c.id, c.width, c.height, c.trim_in_sec, c.duration_sec
                            )
                        })
                        .unwrap_or_else(|| "NO CLIP\nTap +IMP\nto load\nMP4/MOV".to_string());
                    let left = format!(
                        "TC {:02}:{:02}\nZOOM {:.1}x\nTRK:{} CLP:{}\n----------\n{}",
                        m, s, g.zoom, g.tracks.len(), g.clips.len(), sel_line
                    );

                    let vs = self.vpu_stats();
                    let aud = self.audio_stats();
                    let luts = ["REC709", "CINEMA", "TEAL", "NOIR", "WARM", "VIBR"];
                    let lut = luts[(g.fx.lut_id as usize).min(5)];
                    let dec_line = if vs.proxy_pct <= 100 && vs.proxy_partial_ready {
                        format!("CHUNK0 LIVE\nBG-PXY:{}%\n{:.0} fps", vs.proxy_pct, vs.video_fps)
                    } else if vs.proxy_pct <= 100 {
                        format!("CHUNK0:{}%\nVULKAN 4x4\nBUILDING", vs.proxy_pct)
                    } else if vs.is_proxy {
                        let fps_s = if g.playing { format!("{:.0} fps", vs.video_fps) } else { "PAUSED".to_string() };
                        format!("HW-PROXY\n{}x{}\n{fps_s}", vs.width, vs.height)
                    } else if vs.active {
                        let fps_s = if g.playing { format!("{:.0} fps", vs.video_fps) } else { "PAUSED".to_string() };
                        format!(
                            "{}\n{}x{}\n{fps_s}",
                            if vs.is_sw_decoder { "SW-ALL8" } else { "HW-VPU" },
                            vs.width,
                            vs.height
                        )
                    } else {
                        "VPU IDLE\n0% LOAD".to_string()
                    };
                    let aud_tag = if !aud.active {
                        "AUD:OFF".to_string()
                    } else if g.fx.audio_muted {
                        "AUD:MUTE".to_string()
                    } else {
                        format!("AUD:{}k {:.0}%", aud.sample_rate / 1000, g.fx.audio_gain * 100.0)
                    };
                    let right = format!(
                        "{}\n{}\n----------\nLUT:{}\nEXP:{:+.1} CON:{:.1}\nCAS:{:.0}% Z:{:.1}x",
                        dec_line,
                        aud_tag,
                        lut,
                        g.fx.exposure,
                        g.fx.contrast,
                        g.fx.sharpness * 100.0,
                        g.fx.zoom
                    );
                    return format!("{left}|||{right}");
                }
                30 => {
                    return if g.playing { "1".to_string() } else { "0".to_string() };
                }
                _ => {}
            }
        }
        if should_unload {
            if let Some(p) = self.video_player.get() {
                p.unload();
            }
            if let Some(a) = self.audio_player.get() {
                a.unload();
            }
        }
        self.dirty.store(true, Ordering::Release);
        msg
    }

    pub fn on_touch(&self, action: i32, x: f32, y: f32, x2: f32, y2: f32, pointer_count: i32) {
        let w = self.last_width.load(Ordering::Relaxed).max(1) as f32;
        let h = self.last_height.load(Ordering::Relaxed).max(1) as f32;

        let pad = (h * 0.012).clamp(8.0, 14.0);
        let top_reserved = h * 0.085;
        let tl_top = h * 0.61;
        let bottom_reserved = h * 0.085;
        let tl_h = (h - tl_top - bottom_reserved - pad).max(64.0);
        let track_left = w * 0.082;
        let track_right = w - pad - 6.0;
        let track_w = (track_right - track_left).max(100.0);
        let track_gap = 5.0;

        if let Ok(mut g) = self.doc.lock() {
            if action == 0 && y >= top_reserved && y < h * 0.51 {
                if !g.clips.is_empty() {
                    g.playing = !g.playing;
                }
                self.dirty.store(true, Ordering::Release);
                return;
            }

            if g.page != StudioPage::Edit {
                return;
            }

            if pointer_count >= 2 && y >= tl_top - 40.0 {
                let dist = ((x2 - x).hypot(y2 - y)).max(10.0);
                if g.pinch_start_dist <= 1.0 {
                    g.pinch_start_dist = dist;
                    g.pinch_start_zoom = g.zoom;
                } else {
                    g.zoom = (g.pinch_start_zoom * (dist / g.pinch_start_dist)).clamp(0.5, 6.0);
                }
                g.drag = DragMode::None;
                self.dirty.store(true, Ordering::Release);
                return;
            } else {
                g.pinch_start_dist = 0.0;
            }

            let num_tracks = g.tracks.len().max(1);
            let row_h = ((tl_h - 10.0 - track_gap * (num_tracks.saturating_sub(1)) as f32)
                / num_tracks as f32)
                .max(20.0);
            let visible_sec = (g.timeline_len_sec / g.zoom).max(2.0);
            let px_to_sec = visible_sec / track_w;

            match action {
                0 => {
                    if y >= tl_top - 34.0 && y < tl_top && x >= track_left {
                        g.drag = DragMode::Scrub;
                        g.playhead_sec = ((x - track_left) * px_to_sec).clamp(0.0, g.timeline_len_sec);
                    } else if y >= tl_top && y < h - bottom_reserved {
                        let row = ((y - tl_top) / (row_h + track_gap)) as usize;
                        if row < g.tracks.len() {
                            if x >= pad && x < track_left {
                                g.tracks[row].muted = !g.tracks[row].muted;
                                let tid = g.tracks[row].id;
                                let muted = g.tracks[row].muted;
                                klog::log(KLevel::Info, "TRACK", &format!("Track #{tid} muted={muted}"));
                            } else if x >= track_left {
                                let trk_id = g.tracks[row].id;
                                let mut hit = None;
                                for c in &g.clips {
                                    if c.track_id != trk_id {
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
                            }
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
                            let target_row = ((y - tl_top) / (row_h + track_gap)) as usize;
                            let target_video_trk = g
                                .tracks
                                .get(target_row)
                                .filter(|t| t.kind == TrackKind::Video)
                                .map(|t| t.id);
                            if let Some(c) = g.clips.iter_mut().find(|c| c.id == id) {
                                c.start_sec = (orig_start + dx_sec).clamp(0.0, (tl_len - 0.5).max(0.0));
                                if let Some(tid) = target_video_trk {
                                    c.track_id = tid;
                                }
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

        let [cx, cy, cw, ch] = self.preview_rect(width, height);
        push(UiQuad {
            rect: [cx - 2.5, cy - 2.5, cw + 5.0, ch + 5.0],
            color: [0.025, 0.025, 0.032, 1.0],
            border: if g.playing {
                [0.95, 0.38, 0.14, 0.95]
            } else if !g.clips.is_empty() {
                [0.42, 0.44, 0.50, 0.85]
            } else {
                [0.18, 0.18, 0.22, 0.75]
            },
            params: [8.0, 1.8, 0.0, 0.0],
        });
        push(UiQuad {
            rect: [cx, cy, cw, ch],
            color: [0.012, 0.012, 0.016, 1.0],
            border: [0.0, 0.0, 0.0, 0.0],
            params: [6.0, 0.0, 0.0, 0.0],
        });

        if g.page != StudioPage::Edit {
            return n as u32;
        }

        let pad = (height * 0.012).clamp(8.0, 14.0);
        let tl_top = height * 0.61;
        let bottom_reserved = height * 0.085;
        let tl_h = (height - tl_top - bottom_reserved - pad).max(64.0);
        let track_left = width * 0.082;
        let track_right = width - pad - 6.0;
        let track_w = (track_right - track_left).max(100.0);
        let visible_sec = (g.timeline_len_sec / g.zoom).max(2.0);

        push(UiQuad {
            rect: [pad, tl_top - 4.0, width - pad * 2.0, tl_h + 4.0],
            color: [0.055, 0.055, 0.065, 1.0],
            border: [0.20, 0.18, 0.20, 0.9],
            params: [8.0, 1.2, 0.0, 0.0],
        });

        let num_tracks = g.tracks.len().max(1);
        let track_gap = 5.0;
        let row_h = ((tl_h - 10.0 - track_gap * (num_tracks.saturating_sub(1)) as f32)
            / num_tracks as f32)
            .max(20.0);
        let header_w = (track_left - pad - 10.0).max(24.0);

        for (row, trk) in g.tracks.iter().enumerate() {
            let ry = tl_top + 4.0 + (row as f32) * (row_h + track_gap);
            let (accent, label_id) = match trk.kind {
                TrackKind::Video => {
                    let col = if trk.index == 1 {
                        [0.95, 0.38, 0.14, 0.95]
                    } else {
                        [0.32, 0.58, 0.98, 0.95]
                    };
                    let lbl = if trk.index == 1 { 2.0 } else { 1.0 };
                    (col, lbl)
                }
                TrackKind::Fx => ([0.74, 0.34, 0.96, 0.95], 3.0),
                TrackKind::Audio => ([0.16, 0.72, 0.52, 0.95], 4.0),
            };
            let dim = if trk.muted { 0.35 } else { 1.0 };
            push(UiQuad {
                rect: [pad + 6.0, ry, header_w, row_h],
                color: [0.11 * dim, 0.11 * dim, 0.13 * dim, 1.0],
                border: [accent[0] * dim, accent[1] * dim, accent[2] * dim, accent[3]],
                params: [5.0, 1.5, 5.0, label_id],
            });
            push(UiQuad {
                rect: [track_left, ry, track_w, row_h],
                color: [0.085, 0.085, 0.098, 1.0],
                border: [0.15, 0.15, 0.18, 0.65],
                params: [5.0, 1.0, 0.0, 0.0],
            });
        }

        for c in &g.clips {
            let Some(row) = g.tracks.iter().position(|t| t.id == c.track_id) else {
                continue;
            };
            let x0 = track_left + (c.start_sec / visible_sec) * track_w;
            let x1 = track_left + ((c.start_sec + c.duration_sec) / visible_sec) * track_w;
            if x1 < track_left || x0 > track_right {
                continue;
            }
            let cx = x0.max(track_left);
            let cw = (x1.min(track_right) - cx).max(12.0);
            let ry = tl_top + 4.0 + (row as f32) * (row_h + track_gap) + 2.5;
            let ch = (row_h - 5.0).max(12.0);
            let selected = g.selected_id == Some(c.id);
            let dim = if g.tracks[row].muted { 0.38 } else { 1.0 };

            push(UiQuad {
                rect: [cx, ry, cw, ch],
                color: [c.color[0] * dim, c.color[1] * dim, c.color[2] * dim, c.color[3]],
                border: if selected {
                    [1.0, 0.88, 0.35, 1.0]
                } else {
                    [0.95, 0.88, 0.82, 0.38]
                },
                params: [5.0, if selected { 2.4 } else { 1.1 }, c.style, c.seed],
            });

            let h_col = if selected {
                [1.0, 0.90, 0.35, 0.98]
            } else {
                [1.0, 0.92, 0.86, 0.55]
            };
            push(UiQuad {
                rect: [cx + 2.0, ry + 3.0, 4.5, (ch - 6.0).max(4.0)],
                color: h_col,
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
            push(UiQuad {
                rect: [cx + cw - 6.5, ry + 3.0, 4.5, (ch - 6.0).max(4.0)],
                color: h_col,
                border: [0.0, 0.0, 0.0, 0.0],
                params: [2.0, 0.0, 0.0, 0.0],
            });
        }

        let ph_x = (track_left + (g.playhead_sec / visible_sec) * track_w).clamp(track_left, track_right);
        let ph_col = if g.drag == DragMode::Scrub {
            [1.0, 0.86, 0.25, 1.0]
        } else {
            [1.0, 0.36, 0.14, 1.0]
        };
        push(UiQuad {
            rect: [ph_x - 6.0, tl_top - 4.0, 12.0, 10.0],
            color: ph_col,
            border: [1.0, 0.96, 0.90, 0.95],
            params: [3.0, 1.2, 0.0, 0.0],
        });
        push(UiQuad {
            rect: [ph_x - 1.5, tl_top + 4.0, 3.0, (tl_h - 6.0).max(20.0)],
            color: ph_col,
            border: [0.0, 0.0, 0.0, 0.0],
            params: [1.5, 0.0, 0.0, 0.0],
        });

        n as u32
    }
}
