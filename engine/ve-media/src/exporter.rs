use crate::decoder::DecodedVideoFrame;
use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AIMAGE_FORMAT_PRIVATE,
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    COLOR_FORMAT_YUV420_PLANAR, COLOR_FORMAT_YUV420_SEMIPLANAR, MediaNdkApi, media_api,
};
use crate::rife_engine::{PairMotionKind, RifeEngine, RifeModel, classify_pair_rgb};
use crate::vk_exporter::VulkanExportRenderer;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

#[derive(Clone, Copy, Debug)]
pub struct ExportFxParams {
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
    pub uv_mode: u32,
    pub packed_wheels: [u32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct ExportSegment {
    pub src_in_us: i64,
    pub src_out_us: i64,
    pub gap_before_us: i64,
}

enum ExportFrameItem {
    Video {
        frame: Arc<DecodedVideoFrame>,
        tl_pts_us: i64,
        is_cut: bool,
    },
    BlackGap {
        tl_start_us: i64,
        dur_us: i64,
    },
}

#[derive(Clone, Debug)]
pub struct ExportRequest {
    pub codec_hevc: bool,
    pub short_side: u32,
    pub target_fps: u32,
    pub bitrate_mbps: u32,
    pub include_audio: bool,
    pub vfi_model: u8,
    pub segments: Vec<ExportSegment>,
    pub fx: ExportFxParams,
}

#[derive(Clone, Debug)]
pub struct ExportStatus {
    pub state: u8, // 0=IDLE, 1=RUNNING, 2=DONE, 3=ERROR, 4=CANCELLED
    pub pct: u8,
    pub frames_done: u64,
    pub total_frames: u64,
    pub render_fps: f32,
    pub elapsed_sec: f32,
    pub out_mb: f32,
    pub message: String,
}

impl Default for ExportStatus {
    fn default() -> Self {
        Self {
            state: 0,
            pct: 0,
            frames_done: 0,
            total_frames: 0,
            render_fps: 0.0,
            elapsed_sec: 0.0,
            out_mb: 0.0,
            message: "Ready to export directly to Gallery (Movies/Magma)".to_string(),
        }
    }
}

static EXPORT_ACTIVE: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn is_export_active() -> bool {
    EXPORT_ACTIVE.load(Ordering::Relaxed)
}

pub struct ExportManager {
    cancel: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    status: Arc<Mutex<ExportStatus>>,
}

impl Default for ExportManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ExportManager {
    pub fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
            status: Arc::new(Mutex::new(ExportStatus::default())),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    pub fn status(&self) -> ExportStatus {
        self.status.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn start(
        &self,
        raw_src_vid_fd: i32,
        raw_src_aud_fd: i32,
        raw_out_fd: i32,
        req: ExportRequest,
    ) -> Result<String, String> {
        if self.running.swap(true, Ordering::AcqRel) {
            return Err("Export already in progress".to_string());
        }
        let mut st_v: libc::stat = unsafe { core::mem::zeroed() };
        if raw_src_vid_fd < 0 || unsafe { libc::fstat(raw_src_vid_fd, &mut st_v) } != 0 {
            self.running.store(false, Ordering::Release);
            return Err("Invalid source video FD".to_string());
        }
        let src_v = unsafe { libc::dup(raw_src_vid_fd) };
        let out_fd = unsafe { libc::dup(raw_out_fd) };
        if src_v < 0 || out_fd < 0 {
            if src_v >= 0 { unsafe { libc::close(src_v) }; }
            if out_fd >= 0 { unsafe { libc::close(out_fd) }; }
            self.running.store(false, Ordering::Release);
            return Err("dup() failed for export FDs".to_string());
        }
        let mut aud_size = 0i64;
        let src_a = if req.include_audio && raw_src_aud_fd >= 0 {
            let mut st_a: libc::stat = unsafe { core::mem::zeroed() };
            if unsafe { libc::fstat(raw_src_aud_fd, &mut st_a) } == 0 {
                aud_size = st_a.st_size as i64;
                unsafe { libc::dup(raw_src_aud_fd) }
            } else {
                -1
            }
        } else {
            -1
        };

        self.cancel.store(false, Ordering::Release);
        if let Ok(mut g) = self.status.lock() {
            *g = ExportStatus {
                state: 1,
                pct: 1,
                frames_done: 0,
                total_frames: 0,
                render_fps: 0.0,
                elapsed_sec: 0.0,
                out_mb: 0.0,
                message: format!(
                    "Opening Exact-PTS {} {}p{} @ {}Mbps...",
                    if req.codec_hevc { "H.265" } else { "H.264" },
                    req.short_side,
                    req.target_fps,
                    req.bitrate_mbps
                ),
            };
        }

        EXPORT_ACTIVE.store(true, Ordering::Release);
        let cancel = Arc::clone(&self.cancel);
        let running = Arc::clone(&self.running);
        let status = Arc::clone(&self.status);
        let vid_size = st_v.st_size as i64;

        std::thread::spawn(move || {
            klog::set_thread_name("magma-exd");
            let _ = ve_hal::cpu::unpin_current_thread_all_cores();
            let res = run_export_job(
                src_v,
                vid_size,
                src_a,
                aud_size,
                out_fd,
                req,
                Arc::clone(&cancel),
                Arc::clone(&status),
            );
            unsafe {
                libc::close(src_v);
                if src_a >= 0 { libc::close(src_a); }
                libc::close(out_fd);
            }
            if let Err(e) = res {
                let is_c = cancel.load(Ordering::Relaxed);
                klog::log(
                    if is_c { KLevel::Warn } else { KLevel::Err },
                    "EXPORT",
                    &format!("Export {}: {e}", if is_c { "cancelled" } else { "failed" }),
                );
                if let Ok(mut g) = status.lock() {
                    g.state = if is_c { 4 } else { 3 };
                    g.message = e;
                }
            }
            EXPORT_ACTIVE.store(false, Ordering::Release);
            running.store(false, Ordering::Release);
        });

        Ok("Export started -> auto-saves to Gallery (Movies/Magma)".to_string())
    }
}

fn sw_decoders(mime: &str) -> &'static [&'static str] {
    match mime {
        "video/avc" => &["c2.android.avc.decoder", "OMX.google.h264.decoder"],
        "video/hevc" => &["c2.android.hevc.decoder", "OMX.google.hevc.decoder"],
        "video/x-vnd.on2.vp9" => &["c2.android.vp9.decoder", "OMX.google.vp9.decoder"],
        "video/av01" => &["c2.android.av1.decoder", "c2.android.dav1d.decoder"],
        _ => &[],
    }
}

fn align8(v: u32) -> u32 {
    (v & !7).max(64)
}

fn compute_export_dims(src_w: u32, src_h: u32, rot_deg: i32, short_side: u32) -> (u32, u32) {
    let (disp_w, disp_h) = if rot_deg.rem_euclid(360) == 90 || rot_deg.rem_euclid(360) == 270 {
        (src_h.max(64), src_w.max(64))
    } else {
        (src_w.max(64), src_h.max(64))
    };
    let s_target = short_side.clamp(480, 4320) as f64;
    if disp_w >= disp_h {
        let ar = disp_w as f64 / disp_h as f64;
        (align8((s_target * ar).round() as u32), align8(s_target.round() as u32))
    } else {
        let ar = disp_h as f64 / disp_w as f64;
        (align8(s_target.round() as u32), align8((s_target * ar).round() as u32))
    }
}

struct OpenedEncoder {
    enc: *mut c_void,
    stride: usize,
    slice_h: usize,
    is_nv12: bool,
    cfg_fps: u32,
    label: String,
}

/// Opens ByteBuffer NV12/I420 Encoder (HW Venus first, then SW Codec2 fallback).
/// Using ByteBuffer input feeds 100% deterministic uniform PTS to the encoder's rate-controller,
/// completely eliminating wall-clock blur flicker, QP oscillation & bitrate bloat!
fn open_best_bytebuffer_encoder(
    api: &'static MediaNdkApi,
    codec_hevc: bool,
    dst_w: u32,
    dst_h: u32,
    target_fps: u32,
    bitrate_mbps: u32,
) -> Result<OpenedEncoder, String> {
    let pref_mime = if codec_hevc { "video/hevc" } else { "video/avc" };
    let alt_mime = if codec_hevc { "video/avc" } else { "video/hevc" };
    let hw_cfg_fps = target_fps.min(60);

    let mut attempts: Vec<(Option<&str>, &str, u32, &str)> = vec![
        (None, pref_mime, hw_cfg_fps, if target_fps > 60 { "HW-VFI-NN" } else { "HW-NV12" }),
        (None, alt_mime, hw_cfg_fps, "HW-ALT"),
    ];
    // >1080p SW fallback: ALWAYS prefer HEVC Main over Baseline-only SW AVC!
    let is_hi_res = dst_w.max(dst_h) > 1920;
    if codec_hevc || is_hi_res {
        attempts.push((Some("c2.android.hevc.encoder"), "video/hevc", 30, "SW-HEVC"));
        attempts.push((Some("c2.android.avc.encoder"), "video/avc", 30, "SW-AVC"));
    } else {
        attempts.push((Some("c2.android.avc.encoder"), "video/avc", 30, "SW-AVC"));
        attempts.push((Some("c2.android.hevc.encoder"), "video/hevc", 30, "SW-HEVC"));
    }
    attempts.push((Some("c2.android.av1.encoder"), "video/av01", 30, "SW-AV1"));

    let mut last_err = 0i32;
    for (explicit_name, mime, cfg_fps, tag) in attempts {
        for &(cf, is_nv12) in &[
            (COLOR_FORMAT_YUV420_SEMIPLANAR, true),
            (COLOR_FORMAT_YUV420_PLANAR, false),
        ] {
            // True High-Fidelity Bitrate + H.264 High / HEVC Main Profile with fresh-handle retry ladder!
            let is_sw = explicit_name.is_some();
            let max_play_mbps = if is_sw {
                if target_fps > 60 { 200 } else { 120 }
            } else if target_fps > 60 {
                if mime == "video/hevc" { 100 } else { 120 }
            } else {
                100
            };
            let eff_play_mbps = bitrate_mbps.clamp(8, max_play_mbps);
            let raw_enc_mbps = ((eff_play_mbps as f64) * (cfg_fps as f64 / target_fps.max(1) as f64))
                .round()
                .clamp(6.0, if is_sw { 50.0 } else { 60.0 }) as u32;
            // Tight 0.5s GOP at 120fps (60 frames) -> eliminates long-GOP P-frame QP softening!
            let i_frame_int: i32 = if target_fps > 60 {
                if cfg_fps <= 30 { 2 } else { 1 }
            } else {
                1
            };

            let mut try_cfgs: Vec<(u32, bool)> = Vec::with_capacity(8);
            if !is_sw {
                try_cfgs.push((raw_enc_mbps, true));
            }
            try_cfgs.push((raw_enc_mbps, false));
            for &step_m in &[45u32, 36, 28, 20, 16] {
                if raw_enc_mbps > step_m {
                    if !is_sw && step_m >= 36 {
                        try_cfgs.push((step_m, true));
                    }
                    try_cfgs.push((step_m, false));
                }
            }

            let mut opened_enc: *mut c_void = core::ptr::null_mut();
            let mut active_enc_mbps = raw_enc_mbps;
            let mut used_hi_prof = false;
            let mut create_failed = false;

            for (try_mbps, try_hi_prof) in try_cfgs {
                let cand = match explicit_name {
                    Some(nm) => {
                        if let (Some(cfn), Ok(cn)) = (api.codec_create_by_name, CString::new(nm)) {
                            unsafe { cfn(cn.as_ptr()) }
                        } else {
                            core::ptr::null_mut()
                        }
                    }
                    None => {
                        if let Ok(cm) = CString::new(mime) {
                            unsafe { (api.codec_create_encoder_by_type)(cm.as_ptr()) }
                        } else {
                            core::ptr::null_mut()
                        }
                    }
                };
                if cand.is_null() {
                    create_failed = true;
                    break;
                }

                let bps = ((try_mbps as i64) * 1_000_000).min(i32::MAX as i64) as i32;
                let efmt = unsafe { (api.format_new)() };
                if let Ok(cm) = CString::new(mime) {
                    unsafe {
                        (api.format_set_string)(efmt, c"mime".as_ptr(), cm.as_ptr());
                        (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
                        (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
                        (api.format_set_int32)(efmt, c"color-format".as_ptr(), cf);
                        (api.format_set_int32)(efmt, c"bitrate".as_ptr(), bps);
                        (api.format_set_int32)(efmt, c"bitrate-mode".as_ptr(), 1);
                        (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), cfg_fps as i32);
                        (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), i_frame_int);
                        (api.format_set_int32)(efmt, c"max-bframes".as_ptr(), 0);
                        (api.format_set_int32)(efmt, c"color-standard".as_ptr(), 1); // BT.709
                        (api.format_set_int32)(efmt, c"color-transfer".as_ptr(), 3); // SDR
                        (api.format_set_int32)(efmt, c"color-range".as_ptr(), 2);    // Limited
                        (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
                        (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
                        if try_hi_prof {
                            if mime == "video/avc" {
                                (api.format_set_int32)(efmt, c"profile".as_ptr(), 8);      // AVCProfileHigh (CABAC + 8x8 DCT)
                                (api.format_set_int32)(efmt, c"level".as_ptr(), 0x4000);   // AVCLevel42 (1080p60 High up to 62.5M)
                            } else if mime == "video/hevc" {
                                (api.format_set_int32)(efmt, c"profile".as_ptr(), 1);      // HEVCProfileMain
                            }
                        }
                    }
                }
                let cst = unsafe {
                    (api.codec_configure)(
                        cand,
                        efmt,
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        AMEDIACODEC_CONFIGURE_FLAG_ENCODE,
                    )
                };
                unsafe { (api.format_delete)(efmt) };
                if cst != 0 {
                    last_err = cst;
                    unsafe { (api.codec_delete)(cand) };
                    continue;
                }
                if unsafe { (api.codec_start)(cand) } != 0 {
                    unsafe { (api.codec_delete)(cand) };
                    continue;
                }
                opened_enc = cand;
                active_enc_mbps = try_mbps;
                used_hi_prof = try_hi_prof;
                break;
            }
            if create_failed || opened_enc.is_null() {
                continue;
            }
            let enc = opened_enc;
            let actual_play_mbps = ((active_enc_mbps as f64) * (target_fps as f64 / cfg_fps.max(1) as f64)).round() as u32;
            let prof_tag = if used_hi_prof {
                if mime == "video/avc" { "HIGH" } else { "MAIN" }
            } else {
                "DEF"
            };

            let mut stride = dst_w as usize;
            let mut slice_h = dst_h as usize;
            if let Some(get_in_fmt) = api.codec_get_input_format {
                let inf = unsafe { get_in_fmt(enc) };
                if !inf.is_null() {
                    let mut s = 0i32;
                    let mut sh = 0i32;
                    unsafe {
                        if (api.format_get_int32)(inf, c"stride".as_ptr(), &mut s) && s >= dst_w as i32 {
                            stride = s as usize;
                        }
                        if (api.format_get_int32)(inf, c"slice-height".as_ptr(), &mut sh) && sh >= dst_h as i32 {
                            slice_h = sh as usize;
                        }
                        let _ = (api.format_delete)(inf);
                    }
                }
            }

            let label = format!("{tag}({})", explicit_name.unwrap_or(mime));
            klog::log(
                KLevel::Info,
                "EXPORT",
                &format!(
                    "Exact-PTS Encoder ACTIVE: {label} {}x{} @ {}fps (cfg={}fps, enc={}M -> play~{}M, gop={}s, prof={}, s={} sl={} nv12={})",
                    dst_w, dst_h, target_fps, cfg_fps, active_enc_mbps, actual_play_mbps, i_frame_int, prof_tag, stride, slice_h, is_nv12
                ),
            );
            return Ok(OpenedEncoder {
                enc,
                stride,
                slice_h,
                is_nv12,
                cfg_fps,
                label,
            });
        }
    }

    Err(format!(
        "Both HW & Android SW Codec2 rejected {}x{} @ {}fps (last err={last_err}). Check HW+SW Max Probe.",
        dst_w, dst_h, target_fps
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_export_job(
    src_vid_fd: i32,
    vid_size: i64,
    src_aud_fd: i32,
    aud_size: i64,
    out_fd: i32,
    req: ExportRequest,
    cancel: Arc<AtomicBool>,
    status: Arc<Mutex<ExportStatus>>,
) -> Result<(), String> {
    let t0 = read_ticks();
    let api = media_api().map_err(|e| format!("media_api: {e}"))?;

    // 1. Open Source Original Video Extractor
    let v_ext = unsafe { (api.extractor_new)() };
    if v_ext.is_null() {
        return Err("extractor_new failed".to_string());
    }
    if unsafe { (api.extractor_set_data_source_fd)(v_ext, src_vid_fd, 0, vid_size) } != 0 {
        unsafe { (api.extractor_delete)(v_ext) };
        return Err("setDataSourceFd(video) failed".to_string());
    }
    let v_tracks = unsafe { (api.extractor_get_track_count)(v_ext) };
    let mut v_idx = None;
    let mut v_fmt: *mut c_void = core::ptr::null_mut();
    let mut v_mime = String::new();
    for i in 0..v_tracks {
        let f = unsafe { (api.extractor_get_track_format)(v_ext, i) };
        if f.is_null() { continue; }
        let mut mp: *const c_char = core::ptr::null();
        if unsafe { (api.format_get_string)(f, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
            let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy().into_owned();
            if m.starts_with("video/") {
                v_idx = Some(i);
                v_fmt = f;
                v_mime = m;
                break;
            }
        }
        unsafe { (api.format_delete)(f) };
    }
    let Some(tidx) = v_idx else {
        unsafe { (api.extractor_delete)(v_ext) };
        return Err("No video track in source".to_string());
    };

    let mut src_w = 1920i32;
    let mut src_h = 1080i32;
    let mut rot_deg = 0i32;
    let mut src_fps_i32 = 0i32;
    let mut file_dur_us = 10_000_000i64;
    unsafe {
        let _ = (api.format_get_int32)(v_fmt, c"width".as_ptr(), &mut src_w);
        let _ = (api.format_get_int32)(v_fmt, c"height".as_ptr(), &mut src_h);
        let _ = (api.format_get_int32)(v_fmt, c"rotation-degrees".as_ptr(), &mut rot_deg);
        let _ = (api.format_get_int32)(v_fmt, c"frame-rate".as_ptr(), &mut src_fps_i32);
        let _ = (api.format_get_int64)(v_fmt, c"durationUs".as_ptr(), &mut file_dur_us);
        let _ = (api.extractor_select_track)(v_ext, tidx);
        (api.format_set_int32)(v_fmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(v_fmt, c"priority".as_ptr(), 0);
    }

    // Build clamped full-sequence segment list (preserves timeline black gaps & cuts!)
    let mut segments: Vec<ExportSegment> = Vec::new();
    for s in &req.segments {
        let s_in = s.src_in_us.clamp(0, file_dur_us.saturating_sub(50_000));
        let s_out = s.src_out_us.clamp(s_in + 50_000, file_dur_us);
        let gap = s.gap_before_us.clamp(0, 600_000_000);
        if s_out > s_in + 30_000 {
            segments.push(ExportSegment { src_in_us: s_in, src_out_us: s_out, gap_before_us: gap });
        }
    }
    if segments.is_empty() {
        segments.push(ExportSegment { src_in_us: 0, src_out_us: file_dur_us.max(100_000), gap_before_us: 0 });
    }
    let total_tl_dur_us: i64 = segments
        .iter()
        .map(|s| s.gap_before_us.max(0) + (s.src_out_us - s.src_in_us).max(0))
        .sum::<i64>()
        .max(100_000);

    let (dst_w, dst_h) = compute_export_dims(src_w as u32, src_h as u32, rot_deg, req.short_side);
    let target_fps = req.target_fps.clamp(24, 120);
    let allow_rife = if src_fps_i32 > 0 {
        target_fps > (src_fps_i32 as u32).saturating_add(2)
    } else {
        target_fps > 32
    };
    let est_total = ((total_tl_dur_us as f64 / 1e6) * target_fps as f64).round().max(1.0) as u64;
    let (init_priv, init_swap, init_fds) = ve_diag::sensors::quick_mem_fd();
    klog::export_audit_begin(
        target_fps,
        if allow_rife { RifeModel::from_u8(req.vfi_model).tag() } else { "DIRECT-BYPASS" },
        init_priv,
        init_swap,
        init_fds,
    );

    klog::log(
        KLevel::Info,
        "EXPORT",
        &format!(
            "START Full-Sequence {}x{}({}fps) -> {}x{} @ {}fps {}Mbps VFI={} allow_rife={} ({} segs, dur={:.2}s)",
            src_w, src_h, src_fps_i32, dst_w, dst_h, target_fps, req.bitrate_mbps,
            RifeModel::from_u8(req.vfi_model).tag(), allow_rife,
            segments.len(), total_tl_dur_us as f64 / 1e6
        ),
    );
    klog::log(
        KLevel::Info,
        "EXPORT-FX",
        &format!(
            "exp={:+.2} con={:.2} sat={:.2} temp={:+.2} cas={:.2} vig={:.2} lut={} uv={} wheels=[{:08x},{:08x},{:08x},{:08x}]",
            req.fx.exposure, req.fx.contrast, req.fx.saturation, req.fx.temp,
            req.fx.sharpness, req.fx.vignette, req.fx.lut_id, req.fx.uv_mode,
            req.fx.packed_wheels[0], req.fx.packed_wheels[1], req.fx.packed_wheels[2], req.fx.packed_wheels[3]
        ),
    );

    // 2. Open Exact-PTS ByteBuffer Encoder (HW Venus -> SW Codec2 fallback)
    let opened = match open_best_bytebuffer_encoder(
        api,
        req.codec_hevc,
        dst_w,
        dst_h,
        target_fps,
        req.bitrate_mbps,
    ) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                (api.format_delete)(v_fmt);
                (api.extractor_delete)(v_ext);
            }
            return Err(e);
        }
    };
    let enc = opened.enc;
    let enc_stride = opened.stride;
    let enc_slice_h = opened.slice_h;
    let enc_is_nv12 = opened.is_nv12;
    let enc_cfg_fps = opened.cfg_fps;
    let enc_label = opened.label;

    // 3. Create Headless 4-Pass Vulkan Optical-Flow + Grade + NV12 Renderer
    let vk_exp = match VulkanExportRenderer::new_headless(src_w.max(64) as u32, src_h.max(64) as u32, dst_w, dst_h) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                let _ = (api.codec_stop)(enc);
                let _ = (api.codec_delete)(enc);
                (api.format_delete)(v_fmt);
                (api.extractor_delete)(v_ext);
            }
            return Err(e);
        }
    };

    // 4. Open Original Source Decoder -> 8-slot AImageReader (bounded VRAM/FD headroom)
    let mut reader: *mut c_void = core::ptr::null_mut();
    if unsafe {
        (api.image_reader_new_with_usage)(
            src_w.max(64),
            src_h.max(64),
            AIMAGE_FORMAT_PRIVATE,
            AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
            8,
            &mut reader,
        )
    } != 0
        || reader.is_null()
    {
        drop(vk_exp);
        unsafe {
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err("Export AImageReader failed".to_string());
    }
    let mut r_win: *mut c_void = core::ptr::null_mut();
    if unsafe { (api.image_reader_get_window)(reader, &mut r_win) } != 0 || r_win.is_null() {
        drop(vk_exp);
        unsafe {
            (api.image_reader_delete)(reader);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err("Export AImageReader_getWindow failed".to_string());
    }

    let mut dec: *mut c_void = core::ptr::null_mut();
    let mut dec_is_sw = false;
    let mut cands: Vec<(Option<&str>, bool)> = vec![(None, false)];
    for &n in sw_decoders(&v_mime) {
        cands.push((Some(n), true));
    }
    for (cand, is_sw) in cands {
        let c = match cand {
            Some(nm) => {
                if let (Some(cfn), Ok(cn)) = (api.codec_create_by_name, CString::new(nm)) {
                    unsafe { cfn(cn.as_ptr()) }
                } else {
                    core::ptr::null_mut()
                }
            }
            None => {
                if let Ok(cm) = CString::new(v_mime.as_str()) {
                    unsafe { (api.codec_create_decoder_by_type)(cm.as_ptr()) }
                } else {
                    core::ptr::null_mut()
                }
            }
        };
        if c.is_null() { continue; }
        if unsafe { (api.codec_configure)(c, v_fmt, r_win, core::ptr::null_mut(), 0) } == 0
            && unsafe { (api.codec_start)(c) } == 0
        {
            dec = c;
            dec_is_sw = is_sw;
            break;
        }
        unsafe { (api.codec_delete)(c) };
    }
    unsafe { (api.format_delete)(v_fmt) };
    if dec.is_null() {
        drop(vk_exp);
        unsafe {
            (api.image_reader_delete)(reader);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            (api.extractor_delete)(v_ext);
        }
        return Err("Export source decoder open failed".to_string());
    }

    // 5. Optional Audio Passthrough Extractor
    let mut a_ext: *mut c_void = core::ptr::null_mut();
    let mut a_fmt: *mut c_void = core::ptr::null_mut();
    if req.include_audio && src_aud_fd >= 0 && aud_size > 0 {
        let ae = unsafe { (api.extractor_new)() };
        let set_st = if !ae.is_null() {
            unsafe { (api.extractor_set_data_source_fd)(ae, src_aud_fd, 0, aud_size) }
        } else {
            -1
        };
        if !ae.is_null() && set_st == 0 {
            let ac = unsafe { (api.extractor_get_track_count)(ae) };
            for i in 0..ac {
                let f = unsafe { (api.extractor_get_track_format)(ae, i) };
                if f.is_null() { continue; }
                let mut mp: *const c_char = core::ptr::null();
                if unsafe { (api.format_get_string)(f, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
                    let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy().into_owned();
                    if m.starts_with("audio/") {
                        let mut sr = 0i32;
                        let mut ch = 0i32;
                        unsafe {
                            let _ = (api.format_get_int32)(f, c"sample-rate".as_ptr(), &mut sr);
                            let _ = (api.format_get_int32)(f, c"channel-count".as_ptr(), &mut ch);
                            let _ = (api.extractor_select_track)(ae, i);
                            if segments[0].src_in_us > 0 {
                                let _ = (api.extractor_seek_to)(ae, segments[0].src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                            }
                        }
                        let first_apts = unsafe { (api.extractor_get_sample_time)(ae) };
                        klog::log(
                            KLevel::Info,
                            "EXPORT-AUD",
                            &format!("Audio track #{i} '{m}' {sr}Hz/{ch}ch first_pts={first_apts}us (sz={aud_size}B)"),
                        );
                        a_ext = ae;
                        a_fmt = f;
                        break;
                    }
                }
                unsafe { (api.format_delete)(f) };
            }
            if a_ext.is_null() {
                klog::log(KLevel::Warn, "EXPORT-AUD", &format!("No audio/* track found (tracks={ac})"));
                unsafe { (api.extractor_delete)(ae) };
            }
        } else {
            klog::log(KLevel::Warn, "EXPORT-AUD", &format!("Audio extractor open failed (fd={src_aud_fd} sz={aud_size} st={set_st})"));
            if !ae.is_null() { unsafe { (api.extractor_delete)(ae) }; }
        }
    }

    // 6. Open Output MP4 Muxer
    let muxer = unsafe { (api.muxer_new)(out_fd, 0) };
    if muxer.is_null() {
        drop(vk_exp);
        unsafe {
            if !a_fmt.is_null() { (api.format_delete)(a_fmt); }
            if !a_ext.is_null() { (api.extractor_delete)(a_ext); }
            let _ = (api.codec_stop)(dec);
            let _ = (api.codec_delete)(dec);
            (api.image_reader_delete)(reader);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            (api.extractor_delete)(v_ext);
        }
        return Err("AMediaMuxer_new failed on output FD".to_string());
    }

    // 7. Spawn Dedicated GPU Optical-Flow + NV12 + Encoder + Muxer Thread (Pinned Big C6|C7!)
    let (tx, rx) = mpsc::sync_channel::<ExportFrameItem>(4);
    let enc_addr = enc as usize;
    let mux_addr = muxer as usize;
    let aext_addr = a_ext as usize;
    let afmt_addr = a_fmt as usize;
    let cancel_g = Arc::clone(&cancel);
    let status_g = Arc::clone(&status);
    let enc_lbl_g = enc_label.clone();
    let fx_copy = req.fx;
    let vfi_model = RifeModel::from_u8(req.vfi_model);
    let aud_segs = segments.clone();
    let frame_step_us: i64 = (1_000_000 / target_fps as i64).max(8_333);
    let enc_pts_step_us: u64 = (1_000_000 / enc_cfg_fps.max(1) as u64).max(16_666);
    let frame_bytes = (enc_stride * enc_slice_h * 3) / 2;

    let gpu_thread = std::thread::spawn(move || -> (Result<(), String>, bool, u64) {
        klog::set_thread_name("magma-exg");
        let _ = ve_hal::cpu::pin_big_cluster(7);
        let enc_ptr = enc_addr as *mut c_void;
        let mux_ptr = mux_addr as *mut c_void;
        let aext_ptr = aext_addr as *mut c_void;
        let afmt_ptr = afmt_addr as *mut c_void;
        let mut vk = vk_exp;

        let mut mux_started = false;
        let mut v_mux_track: usize = 0;
        let mut a_mux_track: Option<usize> = None;
        let mut aud_eos = aext_ptr.is_null();
        let mut aud_seg_idx: usize = 0;
        let mut aud_tl_off: i64 = aud_segs.first().map(|s| s.gap_before_us.max(0)).unwrap_or(0);
        let mut aud_pkts: u64 = 0;
        let mut mux_v_pkts: u64 = 0;
        let mut max_v_gap_us: i64 = 0;
        let mut last_a_pts: i64 = -1;
        let mut aud_buf = vec![0u8; 256 * 1024];
        let mut pts_fifo: VecDeque<i64> = VecDeque::with_capacity(64);
        let mut last_v_pts: i64 = 0;
        let mut enc_frames: u64 = 0;
        let mut written_bytes: u64 = 0;
        let mut base_out_pts_us: i64 = 0;
        let mut seg_out_idx: u64 = 0;
        let pts_for_step = |idx: u64| -> i64 {
            ((idx as i128 * 1_000_000 + (target_fps as i128 / 2)) / target_fps as i128) as i64
        };
        let mut next_out_pts_us: i64 = 0;
        let mut last_ui_ticks: u64 = 0;
        let mut last_mem_ticks: u64 = 0;
        let mut prev_item: Option<(Arc<DecodedVideoFrame>, i64)> = None;
        let mut render_err: Option<String> = None;
        let mut pending_slot: Option<(usize, i64, u64)> = None;
        let mut next_slot: usize = 0;
        let interp_span_thresh = (frame_step_us * 125) / 100;
        let mut rife_eng: Option<RifeEngine> = None;
        let mut rife_tried = !allow_rife;
        let mut low_rgb_prev: Vec<u8> = Vec::new();
        let mut low_rgb_curr: Vec<u8> = Vec::new();
        let mut flow_rgba16f: Vec<u16> = Vec::new();
        let mut mask_u8: Vec<u8> = Vec::new();
        let mut prev_slot_idx: usize = 0;
        let mut prev_rgb_valid = false;
        let mut last_real_pts_emitted: i64 = i64::MIN;
        let mut last_out_luma: f32 = -1.0;

        let mut drain_encoder = |mux_started: &mut bool,
                                 v_mux_track: &mut usize,
                                 a_mux_track: &mut Option<usize>,
                                 aud_eos: &mut bool,
                                 pts_fifo: &mut VecDeque<i64>,
                                 last_v_pts: &mut i64,
                                 written_bytes: &mut u64,
                                 timeout_us: i64|
         -> bool {
            let mut e_info = AMediaCodecBufferInfo::default();
            loop {
                let eout = unsafe { (api.codec_dequeue_output_buffer)(enc_ptr, &mut e_info, timeout_us) };
                if eout == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                    let of = unsafe { (api.codec_get_output_format)(enc_ptr) };
                    if !of.is_null() && !*mux_started {
                        let vt = unsafe { (api.muxer_add_track)(mux_ptr, of) };
                        unsafe { (api.format_delete)(of); }
                        if vt >= 0 {
                            *v_mux_track = vt as usize;
                            if !afmt_ptr.is_null() {
                                let at = unsafe { (api.muxer_add_track)(mux_ptr, afmt_ptr) };
                                if at >= 0 {
                                    *a_mux_track = Some(at as usize);
                                    klog::log(KLevel::Info, "EXPORT-AUD", &format!("Muxer added audio track={at}"));
                                } else {
                                    klog::log(KLevel::Warn, "EXPORT-AUD", &format!("AMediaMuxer_addTrack(audio) REJECTED err={at}"));
                                }
                            }
                            if unsafe { (api.muxer_start)(mux_ptr) } == 0 {
                                *mux_started = true;
                            }
                        }
                    }
                } else if eout >= 0 {
                    let is_cfg = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;
                    let is_eos = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                    if *mux_started && !is_cfg && e_info.size > 0 {
                        let mut cap = 0usize;
                        let ptr = unsafe { (api.codec_get_output_buffer)(enc_ptr, eout as usize, &mut cap) };
                        let off = e_info.offset.max(0) as usize;
                        let sz = (e_info.size as usize).min(cap.saturating_sub(off));
                        if !ptr.is_null() && sz > 0 {
                            let pts = pts_fifo.pop_front().unwrap_or(*last_v_pts + frame_step_us);
                            if mux_v_pkts > 0 {
                                let gap = pts.saturating_sub(*last_v_pts);
                                if gap > max_v_gap_us {
                                    max_v_gap_us = gap;
                                }
                            }
                            *last_v_pts = pts;
                            let wi = AMediaCodecBufferInfo {
                                offset: 0,
                                size: sz as i32,
                                presentation_time_us: pts,
                                flags: e_info.flags & !AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                            };
                            unsafe {
                                let _ = (api.muxer_write_sample_data)(mux_ptr, *v_mux_track, ptr.add(off), &wi);
                            }
                            mux_v_pkts += 1;
                            *written_bytes = written_bytes.saturating_add(sz as u64);
                            if let Some(at) = *a_mux_track {
                                while !*aud_eos && aud_seg_idx < aud_segs.len() {
                                    let aseg = aud_segs[aud_seg_idx];
                                    // Authoritative EOF check via read_sample_data (CapCut AAC priming packets have negative PTS < 0!)
                                    let asz = unsafe {
                                        (api.extractor_read_sample_data)(aext_ptr, aud_buf.as_mut_ptr(), aud_buf.len())
                                    };
                                    if asz < 0 {
                                        aud_tl_off += (aseg.src_out_us - aseg.src_in_us).max(0);
                                        aud_seg_idx += 1;
                                        if aud_seg_idx >= aud_segs.len() {
                                            *aud_eos = true;
                                            break;
                                        }
                                        aud_tl_off += aud_segs[aud_seg_idx].gap_before_us.max(0);
                                        unsafe {
                                            let _ = (api.extractor_seek_to)(aext_ptr, aud_segs[aud_seg_idx].src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                                        }
                                        continue;
                                    }
                                    let raw_apts = unsafe { (api.extractor_get_sample_time)(aext_ptr) };
                                    if raw_apts >= aseg.src_out_us {
                                        aud_tl_off += (aseg.src_out_us - aseg.src_in_us).max(0);
                                        aud_seg_idx += 1;
                                        if aud_seg_idx >= aud_segs.len() {
                                            *aud_eos = true;
                                            break;
                                        }
                                        aud_tl_off += aud_segs[aud_seg_idx].gap_before_us.max(0);
                                        unsafe {
                                            let _ = (api.extractor_seek_to)(aext_ptr, aud_segs[aud_seg_idx].src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                                        }
                                        continue;
                                    }
                                    if raw_apts < aseg.src_in_us {
                                        unsafe { let _ = (api.extractor_advance)(aext_ptr); }
                                        continue;
                                    }
                                    let mut tl_apts = aud_tl_off + (raw_apts - aseg.src_in_us).max(0);
                                    if tl_apts > pts + 100_000 { break; }
                                    if tl_apts <= last_a_pts { tl_apts = last_a_pts + 1_000; }
                                    last_a_pts = tl_apts;
                                    let ai = AMediaCodecBufferInfo {
                                        offset: 0,
                                        size: asz as i32,
                                        presentation_time_us: tl_apts,
                                        flags: 0,
                                    };
                                    unsafe {
                                        let _ = (api.muxer_write_sample_data)(mux_ptr, at, aud_buf.as_ptr(), &ai);
                                        let _ = (api.extractor_advance)(aext_ptr);
                                    }
                                    aud_pkts += 1;
                                }
                            }
                        }
                    }
                    unsafe { let _ = (api.codec_release_output_buffer)(enc_ptr, eout as usize, false); }
                    if is_eos { return true; }
                } else {
                    break;
                }
            }
            false
        };

        let encode_completed_slot = |vk: &mut VulkanExportRenderer,
                                     slot_id: usize,
                                     mux_pts_us: i64,
                                     enc_idx: u64,
                                     pts_fifo: &mut VecDeque<i64>,
                                     drain: &mut dyn FnMut(&mut VecDeque<i64>, i64) -> bool|
         -> Result<(), String> {
            // Drain encoder output FIRST so we never hit 10ms input starvation!
            let _ = drain(pts_fifo, 0);
            let mut ein: isize = -1;
            for _ in 0..60 {
                ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 4_000) };
                if ein >= 0 { break; }
                let _ = drain(pts_fifo, 2_000);
                if cancel_g.load(Ordering::Relaxed) {
                    return Ok(());
                }
            }
            if ein < 0 {
                return Err("Encoder input buffer starved".to_string());
            }
            let mut dst_cap = 0usize;
            let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc_ptr, ein as usize, &mut dst_cap) };
            if dst_ptr.is_null() || dst_cap < frame_bytes {
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(enc_ptr, ein as usize, 0, 0, enc_idx * enc_pts_step_us, 0);
                }
                return Err(format!("Encoder input buffer too small ({dst_cap} < {frame_bytes})"));
            }
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst_cap) };
            vk.collect_to_encoder_buf(slot_id, dst_slice, enc_stride, enc_slice_h, enc_is_nv12)?;
            unsafe {
                let _ = (api.codec_queue_input_buffer)(
                    enc_ptr,
                    ein as usize,
                    0,
                    frame_bytes,
                    enc_idx * enc_pts_step_us,
                    0,
                );
            }
            pts_fifo.push_back(mux_pts_us);
            let _ = drain(pts_fifo, 0);
            Ok(())
        };

        let submit_pipelined = |vk: &mut VulkanExportRenderer,
                                pending_slot: &mut Option<(usize, i64, u64)>,
                                next_slot: &mut usize,
                                frame: &Arc<DecodedVideoFrame>,
                                mux_pts_us: i64,
                                enc_idx: u64,
                                pts_fifo: &mut VecDeque<i64>,
                                drain: &mut dyn FnMut(&mut VecDeque<i64>, i64) -> bool|
         -> Result<(), String> {
            let cur_s = *next_slot;
            vk.submit_render(cur_s, frame, &fx_copy)?;
            if let Some((ps, pmux, pidx)) = pending_slot.take() {
                encode_completed_slot(vk, ps, pmux, pidx, pts_fifo, drain)?;
            }
            *pending_slot = Some((cur_s, mux_pts_us, enc_idx));
            *next_slot = 1 - cur_s;
            Ok(())
        };

        let encode_gpu_warp_frame = |vk: &mut VulkanExportRenderer,
                                     prev_slot: usize,
                                     mode: u32,
                                     timestep: f32,
                                     scale0: f32,
                                     scale1: f32,
                                     flow_opt: Option<&[u16]>,
                                     mask_opt: Option<&[u8]>,
                                     mux_pts_us: i64,
                                     enc_idx: u64,
                                     pts_fifo: &mut VecDeque<i64>,
                                     drain: &mut dyn FnMut(&mut VecDeque<i64>, i64) -> bool|
         -> Result<f32, String> {
            let _ = drain(pts_fifo, 0);
            let mut ein: isize = -1;
            for _ in 0..60 {
                ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 4_000) };
                if ein >= 0 { break; }
                let _ = drain(pts_fifo, 2_000);
                if cancel_g.load(Ordering::Relaxed) {
                    return Ok(-1.0);
                }
            }
            if ein < 0 {
                return Err("Encoder input buffer starved (RIFE-GPU)".to_string());
            }
            let mut dst_cap = 0usize;
            let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc_ptr, ein as usize, &mut dst_cap) };
            if dst_ptr.is_null() || dst_cap < frame_bytes {
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(enc_ptr, ein as usize, 0, 0, enc_idx * enc_pts_step_us, 0);
                }
                return Err(format!("Encoder input buffer too small ({dst_cap} < {frame_bytes})"));
            }
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst_cap) };
            let avg_y = vk.warp_or_pass_to_encoder_buf(
                prev_slot,
                mode,
                timestep,
                scale0,
                scale1,
                flow_opt,
                mask_opt,
                dst_slice,
                enc_stride,
                enc_slice_h,
                enc_is_nv12,
            )?;
            unsafe {
                let _ = (api.codec_queue_input_buffer)(
                    enc_ptr,
                    ein as usize,
                    0,
                    frame_bytes,
                    enc_idx * enc_pts_step_us,
                    0,
                );
            }
            pts_fifo.push_back(mux_pts_us);
            let _ = drain(pts_fifo, 0);
            Ok(avg_y)
        };

        let encode_black_frame = |mux_pts_us: i64,
                                  enc_idx: u64,
                                  pts_fifo: &mut VecDeque<i64>,
                                  drain: &mut dyn FnMut(&mut VecDeque<i64>, i64) -> bool|
         -> Result<(), String> {
            let _ = drain(pts_fifo, 0);
            let mut ein: isize = -1;
            for _ in 0..60 {
                ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 4_000) };
                if ein >= 0 { break; }
                let _ = drain(pts_fifo, 2_000);
                if cancel_g.load(Ordering::Relaxed) {
                    return Ok(());
                }
            }
            if ein < 0 {
                return Err("Encoder input buffer starved (black gap)".to_string());
            }
            let mut dst_cap = 0usize;
            let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc_ptr, ein as usize, &mut dst_cap) };
            if dst_ptr.is_null() || dst_cap < frame_bytes {
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(enc_ptr, ein as usize, 0, 0, enc_idx * enc_pts_step_us, 0);
                }
                return Err(format!("Encoder input buffer too small ({dst_cap} < {frame_bytes})"));
            }
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, frame_bytes) };
            let y_len = (enc_stride * enc_slice_h).min(frame_bytes);
            dst_slice[..y_len].fill(16u8);  // BT.709 Limited Black Y=16
            dst_slice[y_len..].fill(128u8); // Neutral Chroma Cb/Cr=128 (NV12 & I420)
            unsafe {
                let _ = (api.codec_queue_input_buffer)(
                    enc_ptr,
                    ein as usize,
                    0,
                    frame_bytes,
                    enc_idx * enc_pts_step_us,
                    0,
                );
            }
            pts_fifo.push_back(mux_pts_us);
            let _ = drain(pts_fifo, 0);
            Ok(())
        };

        while let Ok(item) = rx.recv() {
            if cancel_g.load(Ordering::Relaxed) || render_err.is_some() {
                break;
            }
            let ui_tl_pts: i64;
            match item {
                ExportFrameItem::BlackGap { tl_start_us, dur_us } => {
                    // Flush last video frame before emitting black frames, and break optical flow across gap!
                    if let Some((ps, pmux, pidx)) = pending_slot.take() {
                        if let Err(e) = encode_completed_slot(
                            &mut vk,
                            ps,
                            pmux,
                            pidx,
                            &mut pts_fifo,
                            &mut |pf, to| {
                                drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to)
                            },
                        ) {
                            render_err = Some(e);
                            break;
                        }
                    }
                    prev_item = None;
                    prev_rgb_valid = false;
                    if let Some(ref mut eng) = rife_eng { eng.invalidate_cache(); }
                    if enc_frames == 0 {
                        base_out_pts_us = tl_start_us;
                        seg_out_idx = 0;
                        next_out_pts_us = tl_start_us;
                    }
                    let gap_end = tl_start_us + dur_us;
                    while next_out_pts_us + (frame_step_us / 3) < gap_end {
                        if cancel_g.load(Ordering::Relaxed) { break; }
                        if let Err(e) = encode_black_frame(
                            next_out_pts_us,
                            enc_frames,
                            &mut pts_fifo,
                            &mut |pf, to| {
                                drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to)
                            },
                        ) {
                            render_err = Some(e);
                            break;
                        }
                        seg_out_idx += 1;
                        next_out_pts_us = base_out_pts_us + pts_for_step(seg_out_idx);
                        enc_frames += 1;
                        let now_t = read_ticks();
                        if ticks_to_ns(now_t.saturating_sub(last_ui_ticks)) >= 200_000_000 {
                            last_ui_ticks = now_t;
                            let elapsed = ticks_to_ns(now_t.saturating_sub(t0)) as f32 / 1e9;
                            let pct = ((next_out_pts_us * 100) / total_tl_dur_us.max(1)).clamp(1, 99) as u8;
                            if let Ok(mut g) = status_g.lock() {
                                g.pct = pct;
                                g.frames_done = enc_frames;
                                g.total_frames = est_total;
                                g.elapsed_sec = elapsed;
                                g.out_mb = written_bytes as f32 / (1024.0 * 1024.0);
                                g.render_fps = enc_frames as f32 / elapsed.max(0.05);
                                g.message = format!(
                                    "{enc_lbl_g} {}x{}@{}fps | {}% ({:.1} fps)",
                                    dst_w, dst_h, target_fps, pct, g.render_fps
                                );
                            }
                        }
                    }
                    ui_tl_pts = gap_end;
                }
                ExportFrameItem::Video { frame: curr, tl_pts_us: curr_tl_pts, is_cut } => {
                    if is_cut {
                        prev_item = None;
                        prev_rgb_valid = false;
                        if let Some(ref mut eng) = rife_eng { eng.invalidate_cache(); }
                    }
                    // Reject duplicate / non-monotonic decoded PTS so RIFE never sees zero-span frames
                    if let Some((_, prev_tl_pts)) = prev_item {
                        if curr_tl_pts <= prev_tl_pts + 1_000 {
                            continue;
                        }
                    }

                    // Lazy-open Full-Res RIFE ONLY when a pair genuinely needs frame interpolation!
                    if !rife_tried {
                        if let Some((ref prev, prev_tl_pts)) = prev_item {
                            let span = curr_tl_pts - prev_tl_pts;
                            if span > interp_span_thresh {
                                rife_tried = true;
                                if let Some((ps, pmux, pidx)) = pending_slot.take() {
                                    if let Err(e) = encode_completed_slot(
                                        &mut vk, ps, pmux, pidx, &mut pts_fifo,
                                        &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                    ) {
                                        render_err = Some(e);
                                        break;
                                    }
                                }
                                match RifeEngine::open(vfi_model, dst_w, dst_h) {
                                    Ok(eng) => {
                                        let pw = eng.proc_w;
                                        let ph = eng.proc_h;
                                        if let Err(e) = vk.init_rife_flow_warp(pw as u32, ph as u32) {
                                            klog::log(KLevel::Warn, "RIFE", &format!("GPU Flow-Warp init failed ({e}) — clean real-frame hold"));
                                        } else {
                                            low_rgb_prev.resize(pw * ph * 3, 0);
                                            low_rgb_curr.resize(pw * ph * 3, 0);
                                            flow_rgba16f.resize(pw * ph * 4, 0);
                                            mask_u8.resize(pw * ph, 0);
                                            prev_slot_idx = 0;
                                            if let Err(e) = vk.grade_into_slot_and_lowres_rgb24(prev, &fx_copy, prev_slot_idx, &mut low_rgb_prev) {
                                                render_err = Some(e);
                                                break;
                                            }
                                            prev_rgb_valid = true;
                                            rife_eng = Some(eng);
                                        }
                                    }
                                    Err(e) => {
                                        klog::log(KLevel::Warn, "RIFE", &format!("Unavailable ({e}) — clean real-frame hold"));
                                    }
                                }
                            }
                        }
                    }

                    if let Some(ref mut eng) = rife_eng {
                        // Part 2: Full-Res GPU Flow-Warp Pipeline (0 CPU resize, 0 CPU NV12, 100% Native 1080p!)
                        let curr_slot_idx = 1 - prev_slot_idx;
                        if let Err(e) = vk.grade_into_slot_and_lowres_rgb24(&curr, &fx_copy, curr_slot_idx, &mut low_rgb_curr) {
                            render_err = Some(e);
                            break;
                        }
                        if let Some((_, prev_tl_pts)) = prev_item {
                            if !prev_rgb_valid {
                                std::mem::swap(&mut low_rgb_prev, &mut low_rgb_curr);
                                prev_slot_idx = curr_slot_idx;
                                prev_rgb_valid = true;
                                prev_item = Some((curr, curr_tl_pts));
                                ui_tl_pts = curr_tl_pts;
                                continue;
                            }
                            let span = (curr_tl_pts - prev_tl_pts).max(1);
                            let pair_needs_interp = span > interp_span_thresh;
                            let pair_motion = if !pair_needs_interp || span > 250_000 {
                                PairMotionKind::SceneCut
                            } else {
                                classify_pair_rgb(&low_rgb_prev, &low_rgb_curr, eng.proc_w, eng.proc_h)
                            };
                            let half_step = frame_step_us / 2;
                            // For >2x interpolation (90/120fps), compute RIFE flow ONCE per pair at t=0.5
                            // and re-time via GPU Lagrangian midpoint advection (2x-3x faster!).
                            let multi_interp_pair = span > (frame_step_us * 220) / 100;
                            let mut pair_flow_ready = false;
                            let mut emitted = 0u32;
                            while next_out_pts_us <= curr_tl_pts + half_step && emitted < 8 {
                                if cancel_g.load(Ordering::Relaxed) { break; }
                                let raw_t = ((next_out_pts_us - prev_tl_pts) as f32 / span as f32).clamp(0.0, 1.0);
                                // VFR-Safe Exact Real-Frame Anchoring: lock nearest grid slot (±half_step) to each unique real frame!
                                let near_prev = (next_out_pts_us - prev_tl_pts).abs() <= half_step && prev_tl_pts != last_real_pts_emitted;
                                let near_curr = (curr_tl_pts - next_out_pts_us).abs() <= half_step && curr_tl_pts != last_real_pts_emitted;
                                let t = if !pair_needs_interp {
                                    if raw_t < 0.5 { 0.0 } else { 1.0 }
                                } else if near_prev {
                                    0.0
                                } else if near_curr {
                                    1.0
                                } else {
                                    raw_t.clamp(0.05, 0.95)
                                };

                                let enc_res: Result<(), String> = if t <= 0.01 {
                                    let is_dup = prev_tl_pts == last_real_pts_emitted;
                                    last_real_pts_emitted = prev_tl_pts;
                                    match encode_gpu_warp_frame(
                                        &mut vk, prev_slot_idx, 0, 0.0, 1.0, 1.0, None, None,
                                        next_out_pts_us, enc_frames, &mut pts_fifo,
                                        &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                    ) {
                                        Ok(luma) => {
                                            if luma >= 0.0 {
                                                let lj = if last_out_luma >= 0.0 { (luma - last_out_luma).abs() } else { -1.0 };
                                                last_out_luma = luma;
                                                klog::export_audit_frame(if is_dup { 2 } else { 0 }, lj);
                                            }
                                            Ok(())
                                        }
                                        Err(e) => Err(e),
                                    }
                                } else if t >= 0.99 {
                                    let is_dup = curr_tl_pts == last_real_pts_emitted;
                                    last_real_pts_emitted = curr_tl_pts;
                                    match encode_gpu_warp_frame(
                                        &mut vk, prev_slot_idx, 1, 1.0, 1.0, 1.0, None, None,
                                        next_out_pts_us, enc_frames, &mut pts_fifo,
                                        &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                    ) {
                                        Ok(luma) => {
                                            if luma >= 0.0 {
                                                let lj = if last_out_luma >= 0.0 { (luma - last_out_luma).abs() } else { -1.0 };
                                                last_out_luma = luma;
                                                klog::export_audit_frame(if is_dup { 2 } else { 0 }, lj);
                                            }
                                            Ok(())
                                        }
                                        Err(e) => Err(e),
                                    }
                                } else if pair_motion == PairMotionKind::Static {
                                    eng.stats_static_skips += 1;
                                    match encode_gpu_warp_frame(
                                        &mut vk, prev_slot_idx, 0, t, 1.0, 1.0, None, None,
                                        next_out_pts_us, enc_frames, &mut pts_fifo,
                                        &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                    ) {
                                        Ok(luma) => {
                                            if luma >= 0.0 {
                                                let lj = if last_out_luma >= 0.0 { (luma - last_out_luma).abs() } else { -1.0 };
                                                last_out_luma = luma;
                                                klog::export_audit_frame(3, lj);
                                            }
                                            Ok(())
                                        }
                                        Err(e) => Err(e),
                                    }
                                } else if pair_motion == PairMotionKind::SceneCut {
                                    eng.stats_cut_skips += 1;
                                    let cut_mode = if t < 0.5 { 0 } else { 1 };
                                    match encode_gpu_warp_frame(
                                        &mut vk, prev_slot_idx, cut_mode, t, 1.0, 1.0, None, None,
                                        next_out_pts_us, enc_frames, &mut pts_fifo,
                                        &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                    ) {
                                        Ok(luma) => {
                                            if luma >= 0.0 {
                                                let lj = if last_out_luma >= 0.0 { (luma - last_out_luma).abs() } else { -1.0 };
                                                last_out_luma = luma;
                                                klog::export_audit_frame(4, lj);
                                            }
                                            Ok(())
                                        }
                                        Err(e) => Err(e),
                                    }
                                } else {
                                    let need_compute = !multi_interp_pair || !pair_flow_ready;
                                    let r_res = if need_compute {
                                        let query_t = if multi_interp_pair { 0.5 } else { t };
                                        let t_r0 = read_ticks();
                                        let res = eng.compute_flow(&low_rgb_prev, &low_rgb_curr, query_t, &mut flow_rgba16f, &mut mask_u8);
                                        klog::record_stage_us("RIFE_FLOW", ticks_to_ns(read_ticks().saturating_sub(t_r0)) / 1_000);
                                        if res.is_ok() {
                                            pair_flow_ready = true;
                                        }
                                        res
                                    } else {
                                        Ok(())
                                    };
                                    let (sc0, sc1) = if multi_interp_pair {
                                        (2.0 * t, 2.0 * (1.0 - t))
                                    } else {
                                        (1.0, 1.0)
                                    };
                                    match r_res {
                                        Ok(()) => match encode_gpu_warp_frame(
                                            &mut vk, prev_slot_idx, 2, t, sc0, sc1,
                                            if need_compute { Some(&flow_rgba16f) } else { None },
                                            if need_compute { Some(&mask_u8) } else { None },
                                            next_out_pts_us, enc_frames, &mut pts_fifo,
                                            &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                                        ) {
                                            Ok(luma) => {
                                                if luma >= 0.0 {
                                                    let lj = if last_out_luma >= 0.0 { (luma - last_out_luma).abs() } else { -1.0 };
                                                    last_out_luma = luma;
                                                    klog::export_audit_frame(1, lj);
                                                }
                                                Ok(())
                                            }
                                            Err(e) => Err(e),
                                        },
                                        Err(e) => Err(e),
                                    }
                                };
                                if let Err(e) = enc_res {
                                    render_err = Some(e);
                                    break;
                                }
                                seg_out_idx += 1;
                                next_out_pts_us = base_out_pts_us + pts_for_step(seg_out_idx);
                                enc_frames += 1;
                                emitted += 1;

                                let now_t = read_ticks();
                                if ticks_to_ns(now_t.saturating_sub(last_ui_ticks)) >= 250_000_000 {
                                    last_ui_ticks = now_t;
                                    if ticks_to_ns(now_t.saturating_sub(last_mem_ticks)) >= 2_000_000_000 {
                                        last_mem_ticks = now_t;
                                        let (pm, _, pf) = ve_diag::sensors::quick_mem_fd();
                                        klog::export_audit_sample_mem(pm, pf);
                                    }
                                    let elapsed = ticks_to_ns(now_t.saturating_sub(t0)) as f32 / 1e9;
                                    let pct = ((next_out_pts_us * 100) / total_tl_dur_us.max(1)).clamp(1, 99) as u8;
                                    if let Ok(mut g) = status_g.lock() {
                                        g.pct = pct;
                                        g.frames_done = enc_frames;
                                        g.total_frames = est_total;
                                        g.elapsed_sec = elapsed;
                                        g.out_mb = written_bytes as f32 / (1024.0 * 1024.0);
                                        g.render_fps = enc_frames as f32 / elapsed.max(0.05);
                                        g.message = format!(
                                            "{} | {} {}x{}@{}fps | {}% ({:.1} fps)",
                                            eng.model.tag(), enc_lbl_g, dst_w, dst_h, target_fps, pct, g.render_fps
                                        );
                                    }
                                }
                            }
                        } else {
                            let out_pts = if enc_frames == 0 { curr_tl_pts } else { next_out_pts_us.max(curr_tl_pts) };
                            base_out_pts_us = out_pts;
                            seg_out_idx = 0;
                            last_real_pts_emitted = curr_tl_pts;
                            match encode_gpu_warp_frame(
                                &mut vk, prev_slot_idx, 1, 1.0, 1.0, 1.0, None, None,
                                out_pts, enc_frames, &mut pts_fifo,
                                &mut |pf, to| drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to),
                            ) {
                                Ok(luma) => {
                                    if luma >= 0.0 {
                                        last_out_luma = luma;
                                        klog::export_audit_frame(0, -1.0);
                                    }
                                }
                                Err(e) => {
                                    render_err = Some(e);
                                    break;
                                }
                            }
                            seg_out_idx = 1;
                            next_out_pts_us = base_out_pts_us + pts_for_step(seg_out_idx);
                            enc_frames += 1;
                        }
                        std::mem::swap(&mut low_rgb_prev, &mut low_rgb_curr);
                        prev_slot_idx = curr_slot_idx;
                        prev_rgb_valid = true;
                        prev_item = Some((curr, curr_tl_pts));
                        ui_tl_pts = curr_tl_pts;
                    } else {
                        // Non-VFI Fast Path: 2-Slot Async GPU MRT -> NV12 (0 RIFE overhead)
                        if let Some((ref prev, prev_tl_pts)) = prev_item {
                            let span = (curr_tl_pts - prev_tl_pts).max(1);
                            let mut emitted = 0u32;
                            while next_out_pts_us <= curr_tl_pts + (frame_step_us / 3) && emitted < 8 {
                                let raw_t = ((next_out_pts_us - prev_tl_pts) as f32 / span as f32).clamp(0.0, 1.0);
                                let chosen = if raw_t < 0.5 { prev } else { &curr };
                                let res = submit_pipelined(
                                    &mut vk,
                                    &mut pending_slot,
                                    &mut next_slot,
                                    chosen,
                                    next_out_pts_us,
                                    enc_frames,
                                    &mut pts_fifo,
                                    &mut |pf, to| {
                                        drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to)
                                    },
                                );
                                if let Err(e) = res {
                                    render_err = Some(e);
                                    break;
                                }
                                klog::export_audit_frame(0, -1.0);
                                seg_out_idx += 1;
                                next_out_pts_us = base_out_pts_us + pts_for_step(seg_out_idx);
                                enc_frames += 1;
                                emitted += 1;
                                if enc_frames % 20 == 0 {
                                    let (pm, _, pf) = ve_diag::sensors::quick_mem_fd();
                                    klog::export_audit_sample_mem(pm, pf);
                                }
                                if cancel_g.load(Ordering::Relaxed) { break; }
                            }
                        } else {
                            let out_pts = if enc_frames == 0 { curr_tl_pts } else { next_out_pts_us.max(curr_tl_pts) };
                            base_out_pts_us = out_pts;
                            seg_out_idx = 0;
                            let res = submit_pipelined(
                                &mut vk,
                                &mut pending_slot,
                                &mut next_slot,
                                &curr,
                                out_pts,
                                enc_frames,
                                &mut pts_fifo,
                                &mut |pf, to| {
                                    drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to)
                                },
                            );
                            if let Err(e) = res {
                                render_err = Some(e);
                                break;
                            }
                            seg_out_idx = 1;
                            next_out_pts_us = base_out_pts_us + pts_for_step(seg_out_idx);
                            enc_frames += 1;
                        }
                        prev_item = Some((curr, curr_tl_pts));
                        ui_tl_pts = curr_tl_pts;
                    }
                }
            }

            let now_t = read_ticks();
            if enc_frames == 1 || ticks_to_ns(now_t.saturating_sub(last_ui_ticks)) >= 200_000_000 {
                last_ui_ticks = now_t;
                let (pm, _, pf) = ve_diag::sensors::quick_mem_fd();
                klog::export_audit_sample_mem(pm, pf);
                let elapsed = ticks_to_ns(now_t.saturating_sub(t0)) as f32 / 1e9;
                let pct = ((ui_tl_pts * 100) / total_tl_dur_us.max(1)).clamp(1, 99) as u8;
                if let Ok(mut g) = status_g.lock() {
                    g.pct = pct;
                    g.frames_done = enc_frames;
                    g.total_frames = est_total;
                    g.elapsed_sec = elapsed;
                    g.out_mb = written_bytes as f32 / (1024.0 * 1024.0);
                    g.render_fps = enc_frames as f32 / elapsed.max(0.05);
                    g.message = format!(
                        "{enc_lbl_g} {}x{}@{}fps | {}% ({:.1} fps)",
                        dst_w, dst_h, target_fps, pct, g.render_fps
                    );
                }
            }
        }

        // Flush final pipelined GPU slot before EOS
        if render_err.is_none() && !cancel_g.load(Ordering::Relaxed) {
            if let Some((ps, pmux, pidx)) = pending_slot.take() {
                if let Err(e) = encode_completed_slot(
                    &mut vk,
                    ps,
                    pmux,
                    pidx,
                    &mut pts_fifo,
                    &mut |pf, to| {
                        drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, pf, &mut last_v_pts, &mut written_bytes, to)
                    },
                ) {
                    render_err = Some(e);
                }
            }
        }
        drop(prev_item);
        if render_err.is_none() && !cancel_g.load(Ordering::Relaxed) {
            for _ in 0..30 {
                let ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 10_000) };
                if ein >= 0 {
                    unsafe {
                        let _ = (api.codec_queue_input_buffer)(
                            enc_ptr,
                            ein as usize,
                            0,
                            0,
                            enc_frames * enc_pts_step_us,
                            AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        );
                    }
                    break;
                }
                let _ = drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, &mut pts_fifo, &mut last_v_pts, &mut written_bytes, 2_000);
            }
            for _ in 0..160 {
                if cancel_g.load(Ordering::Relaxed)
                    || drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, &mut pts_fifo, &mut last_v_pts, &mut written_bytes, 5_000)
                {
                    break;
                }
            }
            if mux_started {
                if let Some(at) = a_mux_track {
                    while !aud_eos && aud_seg_idx < aud_segs.len() {
                        let aseg = aud_segs[aud_seg_idx];
                        let asz = unsafe { (api.extractor_read_sample_data)(aext_ptr, aud_buf.as_mut_ptr(), aud_buf.len()) };
                        if asz < 0 {
                            aud_tl_off += (aseg.src_out_us - aseg.src_in_us).max(0);
                            aud_seg_idx += 1;
                            if aud_seg_idx >= aud_segs.len() { break; }
                            aud_tl_off += aud_segs[aud_seg_idx].gap_before_us.max(0);
                            unsafe {
                                let _ = (api.extractor_seek_to)(aext_ptr, aud_segs[aud_seg_idx].src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                            }
                            continue;
                        }
                        let raw_apts = unsafe { (api.extractor_get_sample_time)(aext_ptr) };
                        if raw_apts >= aseg.src_out_us {
                            aud_tl_off += (aseg.src_out_us - aseg.src_in_us).max(0);
                            aud_seg_idx += 1;
                            if aud_seg_idx >= aud_segs.len() { break; }
                            aud_tl_off += aud_segs[aud_seg_idx].gap_before_us.max(0);
                            unsafe {
                                let _ = (api.extractor_seek_to)(aext_ptr, aud_segs[aud_seg_idx].src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                            }
                            continue;
                        }
                        if raw_apts < aseg.src_in_us {
                            unsafe { let _ = (api.extractor_advance)(aext_ptr); }
                            continue;
                        }
                        let mut tl_apts = aud_tl_off + (raw_apts - aseg.src_in_us).max(0);
                        if tl_apts <= last_a_pts { tl_apts = last_a_pts + 1_000; }
                        last_a_pts = tl_apts;
                        let ai = AMediaCodecBufferInfo {
                            offset: 0,
                            size: asz as i32,
                            presentation_time_us: tl_apts,
                            flags: 0,
                        };
                        unsafe {
                            let _ = (api.muxer_write_sample_data)(mux_ptr, at, aud_buf.as_ptr(), &ai);
                            let _ = (api.extractor_advance)(aext_ptr);
                        }
                        aud_pkts += 1;
                    }
                }
            }
        }
        drop(rife_eng);
        drop(vk);
        klog::log(
            KLevel::Info,
            "EXPORT",
            &format!("Mux summary: sub={enc_frames}f mux={mux_v_pkts}f max_gap={max_v_gap_us}us audio={aud_pkts}pkts"),
        );
        match render_err {
            Some(e) => (Err(e), mux_started, enc_frames),
            None => (Ok(()), mux_started, enc_frames),
        }
    });

    // 8. Dedicated Fast Multi-Segment Sequence Decoder Loop (All-8 CPU cores)
    let mut d_info = AMediaCodecBufferInfo::default();
    let min_src_step_us: i64 = if target_fps < 45 { (frame_step_us * 7) / 10 } else { 0 };
    let mut tl_offset_us: i64 = 0;

    'seg_loop: for (seg_idx, seg) in segments.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) { break; }
        if seg.gap_before_us >= frame_step_us {
            let gap_item = ExportFrameItem::BlackGap {
                tl_start_us: tl_offset_us,
                dur_us: seg.gap_before_us,
            };
            if tx.send(gap_item).is_err() { break 'seg_loop; }
            tl_offset_us += seg.gap_before_us;
        }
        if seg_idx > 0 || seg.src_in_us > 0 {
            unsafe {
                let _ = (api.codec_flush)(dec);
                let _ = (api.extractor_seek_to)(v_ext, seg.src_in_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
            }
        }
        let mut dec_in_eos = false;
        let mut dec_out_eos = false;
        let mut last_sent_pts: i64 = -100_000;
        let mut first_in_seg = true;

        while !dec_out_eos && !cancel.load(Ordering::Relaxed) {
            for _ in 0..10 {
                if dec_in_eos { break; }
                let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 0) };
                if in_idx < 0 { break; }
                let mut cap = 0usize;
                let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
                if ptr.is_null() || cap == 0 { break; }
                let sample_pts = unsafe { (api.extractor_get_sample_time)(v_ext) };
                let sz = if sample_pts > seg.src_out_us + 200_000 {
                    -1
                } else {
                    unsafe { (api.extractor_read_sample_data)(v_ext, ptr, cap) }
                };
                if sz < 0 {
                    dec_in_eos = true;
                    unsafe {
                        let _ = (api.codec_queue_input_buffer)(
                            dec,
                            in_idx as usize,
                            0,
                            0,
                            0,
                            AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        );
                    }
                    break;
                }
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(dec, in_idx as usize, 0, sz as usize, sample_pts.max(0) as u64, 0);
                    let _ = (api.extractor_advance)(v_ext);
                }
            }

            let out_idx = unsafe { (api.codec_dequeue_output_buffer)(dec, &mut d_info, 1_500) };
            if out_idx >= 0 {
                let is_eos = (d_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                let pts = d_info.presentation_time_us;
                let in_seg = pts + 12_000 >= seg.src_in_us && pts <= seg.src_out_us + 12_000;
                let keep = in_seg
                    && d_info.size > 0
                    && (min_src_step_us == 0 || pts - last_sent_pts >= min_src_step_us || last_sent_pts < 0);

                unsafe { let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, keep); }
                if keep {
                    let mut img: *mut c_void = core::ptr::null_mut();
                    for spin in 0..80 {
                        if cancel.load(Ordering::Relaxed) { break; }
                        if unsafe { (api.image_reader_acquire_next_image)(reader, &mut img) } == 0 && !img.is_null() {
                            break;
                        }
                        if spin < 4 { std::hint::spin_loop(); }
                        else { std::thread::sleep(std::time::Duration::from_micros(250)); }
                    }
                    if !img.is_null() {
                        if let Some(df) = DecodedVideoFrame::from_aimage(
                            api, img, 1, pts, src_w.max(64) as u32, src_h.max(64) as u32, rot_deg, dec_is_sw,
                        ) {
                            last_sent_pts = pts;
                            let tl_pts = tl_offset_us + (pts - seg.src_in_us).max(0);
                            let item = ExportFrameItem::Video {
                                frame: Arc::new(df),
                                tl_pts_us: tl_pts,
                                is_cut: first_in_seg && (seg_idx > 0 || seg.gap_before_us >= frame_step_us),
                            };
                            first_in_seg = false;
                            if tx.send(item).is_err() { break 'seg_loop; }
                        } else {
                            unsafe { (api.image_delete)(img) };
                        }
                    } else if !cancel.load(Ordering::Relaxed) {
                        klog::log(KLevel::Warn, "EXPORT-DEC", &format!("AImage acquire timed out at pts={pts}us"));
                    }
                }
                if is_eos || pts > seg.src_out_us + 40_000 { dec_out_eos = true; }
            } else if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER && dec_in_eos {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        tl_offset_us += (seg.src_out_us - seg.src_in_us).max(0);
    }

    drop(tx);
    let (gpu_res, mux_started, enc_frames) = gpu_thread
        .join()
        .unwrap_or((Err("GPU export thread panicked".to_string()), false, 0));

    unsafe {
        if mux_started { let _ = (api.muxer_stop)(muxer); }
        let _ = (api.muxer_delete)(muxer);
        if !a_fmt.is_null() { (api.format_delete)(a_fmt); }
        if !a_ext.is_null() { (api.extractor_delete)(a_ext); }
        let _ = (api.codec_stop)(enc);
        let _ = (api.codec_delete)(enc);
        let _ = (api.codec_stop)(dec);
        let _ = (api.codec_delete)(dec);
        (api.image_reader_delete)(reader);
        let _ = (api.extractor_delete)(v_ext);
    }

    if cancel.load(Ordering::Relaxed) {
        let elapsed = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e9;
        let avg_fps = enc_frames as f32 / elapsed.max(0.05);
        let (end_priv, end_swap, end_fds) = ve_diag::sensors::quick_mem_fd();
        let audit_line = klog::export_audit_finish(avg_fps, end_priv, end_swap, end_fds);
        if !audit_line.is_empty() {
            klog::log(KLevel::Info, "EXPORT", &audit_line);
        }
        return Err("Export cancelled by user".to_string());
    }
    gpu_res?;
    if !mux_started || enc_frames < 2 {
        return Err("Encoder produced 0 frames".to_string());
    }

    let mut ost: libc::stat = unsafe { core::mem::zeroed() };
    let out_mb = if unsafe { libc::fstat(out_fd, &mut ost) } == 0 {
        ost.st_size as f32 / (1024.0 * 1024.0)
    } else {
        0.0
    };
    let elapsed = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e9;
    let avg_fps = enc_frames as f32 / elapsed.max(0.05);
    let (end_priv, end_swap, end_fds) = ve_diag::sensors::quick_mem_fd();
    let audit_line = klog::export_audit_finish(avg_fps, end_priv, end_swap, end_fds);
    let done_msg = format!(
        "DONE! {enc_label} {}x{}@{}fps | {enc_frames}f ({out_mb:.1}MB) in {elapsed:.1}s ({avg_fps:.1} fps)",
        dst_w, dst_h, target_fps
    );
    klog::log(KLevel::Info, "EXPORT", &done_msg);
    if !audit_line.is_empty() {
        klog::log(KLevel::Info, "EXPORT", &audit_line);
    }
    if let Ok(mut g) = status.lock() {
        *g = ExportStatus {
            state: 2,
            pct: 100,
            frames_done: enc_frames,
            total_frames: enc_frames,
            render_fps: avg_fps,
            elapsed_sec: elapsed,
            out_mb,
            message: done_msg,
        };
    }
    Ok(())
}
