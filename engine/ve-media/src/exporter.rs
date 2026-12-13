use crate::decoder::DecodedVideoFrame;
use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AIMAGE_FORMAT_PRIVATE,
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    COLOR_FORMAT_SURFACE, MediaNdkApi, media_api,
};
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

#[derive(Clone, Debug)]
pub struct ExportRequest {
    pub codec_hevc: bool,
    pub short_side: u32,
    pub target_fps: u32,
    pub bitrate_mbps: u32,
    pub include_audio: bool,
    pub trim_in_sec: f32,
    pub clip_dur_sec: f32,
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
                    "Opening {} {}p{} @ {}Mbps (HW + SW fallback)...",
                    if req.codec_hevc { "H.265" } else { "H.264" },
                    req.short_side,
                    req.target_fps,
                    req.bitrate_mbps
                ),
            };
        }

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

/// Multi-Tier Encoder Opener:
/// Tier 1: Hardware VPU Surface Encoder (requested codec + FPS)
/// Tier 2: Hardware VPU Surface Encoder (30/60fps header, real target_fps PTS)
/// Tier 3: Software Codec2 Surface Encoder (c2.android.hevc.encoder / c2.android.avc.encoder -> unlocks 4K/2K/120fps on SD695!)
fn open_best_surface_encoder(
    api: &'static MediaNdkApi,
    codec_hevc: bool,
    dst_w: u32,
    dst_h: u32,
    target_fps: u32,
    bitrate_mbps: u32,
) -> Result<(*mut c_void, *mut c_void, String), String> {
    let create_surf = api
        .codec_create_input_surface
        .ok_or_else(|| "AMediaCodec_createInputSurface unavailable".to_string())?;

    let mut attempts: Vec<(Option<&str>, &str, u32, i32, &str)> = Vec::new();
    let pref_mime = if codec_hevc { "video/hevc" } else { "video/avc" };
    let alt_mime = if codec_hevc { "video/avc" } else { "video/hevc" };

    // CRITICAL SD695 / QUALCOMM VENUS FIX:
    // Configuring 1080p with frame-rate > 60 silently stalls Qualcomm DSP (0 output packets!).
    // Configuring frame-rate = 60 while muxing exact 90fps/120fps PTS encodes ALL 1228 real frames in HW!
    let hw_cfg_fps = if target_fps > 60 && (dst_w as u64 * dst_h as u64) >= 1280 * 720 {
        60
    } else {
        target_fps
    };
    // Prefer VBR (1) on Surface input to avoid CBR wall-clock gap padding (fixes 151-196MB bloat!)
    attempts.push((None, pref_mime, hw_cfg_fps, 1, if target_fps > 60 { "HW-HI-FPS" } else { "HW-VBR" }));
    attempts.push((None, pref_mime, hw_cfg_fps, 2, "HW-CBR"));
    attempts.push((None, alt_mime, hw_cfg_fps, 1, "HW-ALT"));

    // Tier 2: SW Codec2 Surface Fallback (H.264/H.265 + Android 14 VP9/AV1 for >1080p!)
    if codec_hevc {
        attempts.push((Some("c2.android.hevc.encoder"), "video/hevc", 30, 1, "SW-HEVC"));
        attempts.push((Some("c2.android.avc.encoder"), "video/avc", 30, 1, "SW-AVC"));
    } else {
        attempts.push((Some("c2.android.avc.encoder"), "video/avc", 30, 1, "SW-AVC"));
        attempts.push((Some("c2.android.hevc.encoder"), "video/hevc", 30, 1, "SW-HEVC"));
    }
    attempts.push((Some("c2.android.av1.encoder"), "video/av01", 30, 1, "SW-AV1"));

    let mut last_err = 0i32;
    for (explicit_name, mime, cfg_fps, br_mode, tag) in attempts {
        let enc = match explicit_name {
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
        if enc.is_null() {
            continue;
        }

        // Compensate Vulkan Surface wall-clock interval (~2.2x slower than real-time on 4K SW decode)
        // so 24Mbps target outputs ~25-35MB (not 151-196MB!)
        let is_sw = explicit_name.is_some();
        let surface_comp = if is_sw { 0.65 } else { 0.45 };
        let scaled_mbps = ((bitrate_mbps as f64) * surface_comp * (cfg_fps as f64 / target_fps.max(1) as f64)).round() as u32;
        let cap_mbps = if is_sw { scaled_mbps.clamp(4, 18) } else { scaled_mbps.clamp(4, 34) };
        let bps = ((cap_mbps as i64) * 1_000_000).min(i32::MAX as i64) as i32;

        let efmt = unsafe { (api.format_new)() };
        if let Ok(cm) = CString::new(mime) {
            unsafe {
                (api.format_set_string)(efmt, c"mime".as_ptr(), cm.as_ptr());
                (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
                (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
                (api.format_set_int32)(efmt, c"color-format".as_ptr(), COLOR_FORMAT_SURFACE);
                (api.format_set_int32)(efmt, c"bitrate".as_ptr(), bps);
                (api.format_set_int32)(efmt, c"bitrate-mode".as_ptr(), br_mode);
                (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), cfg_fps as i32);
                (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
                (api.format_set_int32)(efmt, c"max-bframes".as_ptr(), 0);
                (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
                (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
            }
        }
        let cst = unsafe {
            (api.codec_configure)(
                enc,
                efmt,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                AMEDIACODEC_CONFIGURE_FLAG_ENCODE,
            )
        };
        unsafe { (api.format_delete)(efmt) };
        if cst != 0 {
            last_err = cst;
            unsafe { (api.codec_delete)(enc) };
            continue;
        }

        let mut win: *mut c_void = core::ptr::null_mut();
        if unsafe { create_surf(enc, &mut win) } != 0 || win.is_null() {
            unsafe { (api.codec_delete)(enc) };
            continue;
        }
        if unsafe { (api.codec_start)(enc) } != 0 {
            unsafe {
                if let Some(rel) = api.native_window_release { rel(win); }
                (api.codec_delete)(enc);
            }
            continue;
        }

        let label = format!("{tag}({})", explicit_name.unwrap_or(mime));
        klog::log(
            KLevel::Info,
            "EXPORT",
            &format!("Encoder ACTIVE: {label} {}x{} @ {}fps ({}Mbps)", dst_w, dst_h, target_fps, cap_mbps),
        );
        return Ok((enc, win, label));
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
    let sig_eos = api
        .codec_signal_end_of_input_stream
        .ok_or_else(|| "AMediaCodec_signalEndOfInputStream unavailable".to_string())?;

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
    let mut file_dur_us = 10_000_000i64;
    unsafe {
        let _ = (api.format_get_int32)(v_fmt, c"width".as_ptr(), &mut src_w);
        let _ = (api.format_get_int32)(v_fmt, c"height".as_ptr(), &mut src_h);
        let _ = (api.format_get_int32)(v_fmt, c"rotation-degrees".as_ptr(), &mut rot_deg);
        let _ = (api.format_get_int64)(v_fmt, c"durationUs".as_ptr(), &mut file_dur_us);
        let _ = (api.extractor_select_track)(v_ext, tidx);
        (api.format_set_int32)(v_fmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(v_fmt, c"priority".as_ptr(), 0);
    }

    // Apply timeline Trim/Split range on ORIGINAL source video!
    let trim_start_us = (req.trim_in_sec.max(0.0) * 1_000_000.0) as i64;
    let clip_dur_us = if req.clip_dur_sec > 0.25 {
        ((req.clip_dur_sec * 1_000_000.0) as i64).min(file_dur_us.saturating_sub(trim_start_us).max(100_000))
    } else {
        file_dur_us.saturating_sub(trim_start_us).max(100_000)
    };
    let trim_end_us = trim_start_us + clip_dur_us;
    if trim_start_us > 0 {
        unsafe {
            let _ = (api.extractor_seek_to)(v_ext, trim_start_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
        }
    }

    let (dst_w, dst_h) = compute_export_dims(src_w as u32, src_h as u32, rot_deg, req.short_side);
    let target_fps = req.target_fps.clamp(24, 120);
    let est_total = ((clip_dur_us as f64 / 1e6) * target_fps as f64).round().max(1.0) as u64;

    klog::log(
        KLevel::Info,
        "EXPORT",
        &format!(
            "START Original {}x{} -> {}x{} @ {}fps {}Mbps (trim={:.2}s..{:.2}s)",
            src_w, src_h, dst_w, dst_h, target_fps, req.bitrate_mbps,
            trim_start_us as f64 / 1e6, trim_end_us as f64 / 1e6
        ),
    );

    // 2. Open Best Encoder (HW Surface -> SW Codec2 Surface Fallback!)
    let (enc, enc_win, enc_label) = match open_best_surface_encoder(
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

    // 3. Create Vulkan Export Renderer (Optical Flow + Bicubic/CAS + DaVinci Wheels + LUT + 3D)
    let vk_exp = match VulkanExportRenderer::new(enc_win, dst_w, dst_h) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                let _ = (api.codec_stop)(enc);
                let _ = (api.codec_delete)(enc);
                if let Some(rel) = api.native_window_release { rel(enc_win); }
                (api.format_delete)(v_fmt);
                (api.extractor_delete)(v_ext);
            }
            return Err(e);
        }
    };

    // 4. Open Original Source Decoder -> 8-slot AImageReader (prev + curr + 2 in-flight safe!)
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
            if let Some(rel) = api.native_window_release { rel(enc_win); }
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err("Export AImageReader failed".to_string());
    }
    let mut r_win: *mut c_void = core::ptr::null_mut();
    let _ = unsafe { (api.image_reader_get_window)(reader, &mut r_win) };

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
            if let Some(rel) = api.native_window_release { rel(enc_win); }
            (api.extractor_delete)(v_ext);
        }
        return Err("Export source decoder open failed".to_string());
    }

    // 5. Optional Audio Passthrough Extractor (aligned to trim_start_us!)
    let mut a_ext: *mut c_void = core::ptr::null_mut();
    let mut a_fmt: *mut c_void = core::ptr::null_mut();
    if req.include_audio && src_aud_fd >= 0 && aud_size > 0 {
        let ae = unsafe { (api.extractor_new)() };
        if !ae.is_null() && unsafe { (api.extractor_set_data_source_fd)(ae, src_aud_fd, 0, aud_size) } == 0 {
            let ac = unsafe { (api.extractor_get_track_count)(ae) };
            for i in 0..ac {
                let f = unsafe { (api.extractor_get_track_format)(ae, i) };
                if f.is_null() { continue; }
                let mut mp: *const c_char = core::ptr::null();
                if unsafe { (api.format_get_string)(f, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
                    let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy();
                    if m.starts_with("audio/") {
                        unsafe {
                            let _ = (api.extractor_select_track)(ae, i);
                            if trim_start_us > 0 {
                                let _ = (api.extractor_seek_to)(ae, trim_start_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                            }
                        }
                        a_ext = ae;
                        a_fmt = f;
                        break;
                    }
                }
                unsafe { (api.format_delete)(f) };
            }
            if a_ext.is_null() {
                unsafe { (api.extractor_delete)(ae) };
            }
        } else if !ae.is_null() {
            unsafe { (api.extractor_delete)(ae) };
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
            if let Some(rel) = api.native_window_release { rel(enc_win); }
            (api.extractor_delete)(v_ext);
        }
        return Err("AMediaMuxer_new failed on output FD".to_string());
    }

    // 7. Spawn Dedicated GPU Grade + Optical-Flow + Encoder + Muxer Thread (2-Thread Pipelined Export!)
    let (tx, rx) = mpsc::sync_channel::<Arc<DecodedVideoFrame>>(3);
    let enc_addr = enc as usize;
    let mux_addr = muxer as usize;
    let aext_addr = a_ext as usize;
    let afmt_addr = a_fmt as usize;
    let cancel_g = Arc::clone(&cancel);
    let status_g = Arc::clone(&status);
    let enc_lbl_g = enc_label.clone();
    let fx_copy = req.fx;
    let frame_step_us: i64 = (1_000_000 / target_fps as i64).max(8_333);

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
        let mut aud_buf = vec![0u8; 64 * 1024];
        let mut pts_fifo: VecDeque<i64> = VecDeque::with_capacity(64);
        let mut last_v_pts: i64 = 0;
        let mut enc_frames: u64 = 0;
        let mut written_bytes: u64 = 0;
        let mut next_out_pts_us: i64 = 0;
        let mut last_ui_ticks: u64 = 0;
        let mut prev_frame: Option<Arc<DecodedVideoFrame>> = None;
        let mut render_err: Option<String> = None;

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
                                if at >= 0 { *a_mux_track = Some(at as usize); }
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
                            *written_bytes = written_bytes.saturating_add(sz as u64);
                            *written_bytes = written_bytes.saturating_add(sz as u64);
                            if let Some(at) = *a_mux_track {
                                while !*aud_eos {
                                    let raw_apts = unsafe { (api.extractor_get_sample_time)(aext_ptr) };
                                    if raw_apts < 0 || raw_apts > trim_end_us + 200_000 {
                                        *aud_eos = true;
                                        break;
                                    }
                                    if raw_apts < trim_start_us {
                                        unsafe { let _ = (api.extractor_advance)(aext_ptr); }
                                        continue;
                                    }
                                    let rel_apts = raw_apts - trim_start_us;
                                    if rel_apts > pts + 100_000 {
                                        break;
                                    }
                                    let asz = unsafe {
                                        (api.extractor_read_sample_data)(aext_ptr, aud_buf.as_mut_ptr(), aud_buf.len())
                                    };
                                    if asz < 0 {
                                        *aud_eos = true;
                                        break;
                                    }
                                    let ai = AMediaCodecBufferInfo {
                                        offset: 0,
                                        size: asz as i32,
                                        presentation_time_us: rel_apts,
                                        flags: 0,
                                    };
                                    unsafe {
                                        let _ = (api.muxer_write_sample_data)(mux_ptr, at, aud_buf.as_ptr(), &ai);
                                        let _ = (api.extractor_advance)(aext_ptr);
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        let _ = (api.codec_release_output_buffer)(enc_ptr, eout as usize, false);
                    }
                    if is_eos { return true; }
                } else {
                    break;
                }
            }
            false
        };

        while let Ok(curr) = rx.recv() {
            if cancel_g.load(Ordering::Relaxed) || render_err.is_some() {
                break;
            }
            let curr_rel_pts = (curr.pts_us - trim_start_us).max(0);
            if let Some(ref prev) = prev_frame {
                let prev_rel_pts = (prev.pts_us - trim_start_us).max(0);
                let span = (curr_rel_pts - prev_rel_pts).max(1);
                let mut emitted = 0u32;
                while next_out_pts_us <= curr_rel_pts + (frame_step_us / 3) && emitted < 6 {
                    let t = ((next_out_pts_us - prev_rel_pts) as f32 / span as f32).clamp(0.0, 1.0);
                    if let Err(e) = vk.render_and_present(Arc::clone(prev), Arc::clone(&curr), t, &fx_copy) {
                        render_err = Some(e);
                        break;
                    }
                    pts_fifo.push_back(next_out_pts_us);
                    next_out_pts_us += frame_step_us;
                    enc_frames += 1;
                    emitted += 1;
                    let _ = drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, &mut pts_fifo, &mut last_v_pts, &mut written_bytes, 0);
                    if enc_frames >= 28 && !mux_started {
                        render_err = Some(format!(
                            "Encoder {} stalled (0 packets after 28f) — hardware rejected {}x{}@{}fps",
                            enc_lbl_g, dst_w, dst_h, target_fps
                        ));
                        break;
                    }
                    if cancel_g.load(Ordering::Relaxed) {
                        break;
                    }
                }
            } else {
                if let Err(e) = vk.render_and_present(Arc::clone(&curr), Arc::clone(&curr), 1.0, &fx_copy) {
                    render_err = Some(e);
                    break;
                }
                pts_fifo.push_back(0);
                next_out_pts_us = frame_step_us;
                enc_frames += 1;
                let _ = drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, &mut pts_fifo, &mut last_v_pts, &mut written_bytes, 0);
            }
            prev_frame = Some(curr);

            // Time-based 200ms progress updates (fixes odd-number 1/1228 progress freeze at 90/120fps!)
            let now_t = read_ticks();
            if enc_frames == 1 || ticks_to_ns(now_t.saturating_sub(last_ui_ticks)) >= 200_000_000 {
                last_ui_ticks = now_t;
                let elapsed = ticks_to_ns(now_t.saturating_sub(t0)) as f32 / 1e9;
                let pct = ((curr_rel_pts * 100) / clip_dur_us.max(1)).clamp(1, 99) as u8;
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

        // Flush GPU & release all prev/curr AImages BEFORE returning!
        drop(prev_frame);
        vk.wait_idle_and_release_frames();
        if render_err.is_none() && !cancel_g.load(Ordering::Relaxed) {
            unsafe { let _ = sig_eos(enc_ptr); }
            for _ in 0..160 {
                if cancel_g.load(Ordering::Relaxed)
                    || drain_encoder(&mut mux_started, &mut v_mux_track, &mut a_mux_track, &mut aud_eos, &mut pts_fifo, &mut last_v_pts, &mut written_bytes, 5_000)
                {
                    break;
                }
            }
            if mux_started {
                if let Some(at) = a_mux_track {
                    while !aud_eos {
                        let raw_apts = unsafe { (api.extractor_get_sample_time)(aext_ptr) };
                        if raw_apts < 0 || raw_apts > trim_end_us + 200_000 { break; }
                        if raw_apts < trim_start_us {
                            unsafe { let _ = (api.extractor_advance)(aext_ptr); }
                            continue;
                        }
                        let asz = unsafe { (api.extractor_read_sample_data)(aext_ptr, aud_buf.as_mut_ptr(), aud_buf.len()) };
                        if asz < 0 { break; }
                        let ai = AMediaCodecBufferInfo {
                            offset: 0,
                            size: asz as i32,
                            presentation_time_us: raw_apts - trim_start_us,
                            flags: 0,
                        };
                        unsafe {
                            let _ = (api.muxer_write_sample_data)(mux_ptr, at, aud_buf.as_ptr(), &ai);
                            let _ = (api.extractor_advance)(aext_ptr);
                        }
                    }
                }
            }
        }
        drop(vk);
        match render_err {
            Some(e) => (Err(e), mux_started, enc_frames),
            None => (Ok(()), mux_started, enc_frames),
        }
    });

    // 8. Main Export Thread: Dedicated Fast Source Decoder Loop -> sends Arc<DecodedVideoFrame> to gpu_thread
    let mut dec_in_eos = false;
    let mut dec_out_eos = false;
    let mut d_info = AMediaCodecBufferInfo::default();
    let mut last_sent_pts: i64 = -100_000;
    let min_src_step_us: i64 = if target_fps < 45 { (frame_step_us * 7) / 10 } else { 0 };

    while !dec_out_eos && !cancel.load(Ordering::Relaxed) {
        for _ in 0..10 {
            if dec_in_eos { break; }
            let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 0) };
            if in_idx < 0 { break; }
            let mut cap = 0usize;
            let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 { break; }
            let sample_pts = unsafe { (api.extractor_get_sample_time)(v_ext) };
            let sz = if sample_pts > trim_end_us + 200_000 {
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
            let in_trim = pts + 16_000 >= trim_start_us && pts <= trim_end_us + 16_000;
            let keep = in_trim
                && d_info.size > 0
                && (min_src_step_us == 0 || pts - last_sent_pts >= min_src_step_us || last_sent_pts < 0);

            unsafe {
                let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, keep);
            }
            if keep {
                let mut img: *mut c_void = core::ptr::null_mut();
                for spin in 0..20 {
                    if cancel.load(Ordering::Relaxed) { break; }
                    if unsafe { (api.image_reader_acquire_next_image)(reader, &mut img) } == 0 && !img.is_null() {
                        break;
                    }
                    if spin < 3 { std::hint::spin_loop(); }
                    else { std::thread::sleep(std::time::Duration::from_micros(250)); }
                }
                if !img.is_null() {
                    if let Some(df) = DecodedVideoFrame::from_aimage(
                        api,
                        img,
                        1,
                        pts,
                        src_w.max(64) as u32,
                        src_h.max(64) as u32,
                        rot_deg,
                        dec_is_sw,
                    ) {
                        last_sent_pts = pts;
                        if tx.send(Arc::new(df)).is_err() {
                            break;
                        }
                    } else {
                        unsafe { (api.image_delete)(img) };
                    }
                }
            }
            if is_eos || pts > trim_end_us + 50_000 {
                dec_out_eos = true;
            }
        } else if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER && dec_in_eos {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    drop(tx);
    let (gpu_res, mux_started, enc_frames) = gpu_thread
        .join()
        .unwrap_or((Err("GPU export thread panicked".to_string()), false, 0));

    // Safe cleanup: gpu_thread has already dropped VulkanExportRenderer and all AImages!
    unsafe {
        if mux_started {
            let _ = (api.muxer_stop)(muxer);
        }
        let _ = (api.muxer_delete)(muxer);
        if !a_fmt.is_null() { (api.format_delete)(a_fmt); }
        if !a_ext.is_null() { (api.extractor_delete)(a_ext); }
        let _ = (api.codec_stop)(enc);
        let _ = (api.codec_delete)(enc);
        if let Some(rel) = api.native_window_release { rel(enc_win); }
        let _ = (api.codec_stop)(dec);
        let _ = (api.codec_delete)(dec);
        (api.image_reader_delete)(reader);
        let _ = (api.extractor_delete)(v_ext);
    }

    gpu_res?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Export cancelled by user".to_string());
    }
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
    let done_msg = format!(
        "DONE! {enc_label} {}x{}@{}fps | {enc_frames}f ({out_mb:.1}MB) in {elapsed:.1}s ({avg_fps:.1} fps)",
        dst_w, dst_h, target_fps
    );
    klog::log(KLevel::Info, "EXPORT", &done_msg);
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
