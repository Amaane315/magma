use crate::decoder::DecodedVideoFrame;
use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AIMAGE_FORMAT_PRIVATE,
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMediaCodecBufferInfo, COLOR_FORMAT_SURFACE, media_api,
};
use crate::vk_exporter::VulkanExportRenderer;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
    pub short_side: u32, // 720, 1080, 1440, 2160 (4K), 4320 (8K)
    pub target_fps: u32, // 24, 30, 60, 120
    pub bitrate_mbps: u32,
    pub include_audio: bool,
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
            message: "Ready to export".to_string(),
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
                    "Initializing {} {}p{} @ {}Mbps...",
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
            klog::set_thread_name("magma-exp");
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
                if src_a >= 0 {
                    libc::close(src_a);
                }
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

        Ok("Export job started in Render Queue".to_string())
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
        let dh = align8(s_target.round() as u32);
        let dw = align8((s_target * ar).round() as u32);
        (dw, dh)
    } else {
        let ar = disp_h as f64 / disp_w as f64;
        let dw = align8(s_target.round() as u32);
        let dh = align8((s_target * ar).round() as u32);
        (dw, dh)
    }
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
    let create_surf = api
        .codec_create_input_surface
        .ok_or_else(|| "AMediaCodec_createInputSurface unavailable".to_string())?;
    let sig_eos = api
        .codec_signal_end_of_input_stream
        .ok_or_else(|| "AMediaCodec_signalEndOfInputStream unavailable".to_string())?;

    // 1. Open Source Video Extractor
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
    let mut dur_us = 10_000_000i64;
    unsafe {
        let _ = (api.format_get_int32)(v_fmt, c"width".as_ptr(), &mut src_w);
        let _ = (api.format_get_int32)(v_fmt, c"height".as_ptr(), &mut src_h);
        let _ = (api.format_get_int32)(v_fmt, c"rotation-degrees".as_ptr(), &mut rot_deg);
        let _ = (api.format_get_int64)(v_fmt, c"durationUs".as_ptr(), &mut dur_us);
        let _ = (api.extractor_select_track)(v_ext, tidx);
        (api.format_set_int32)(v_fmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(v_fmt, c"priority".as_ptr(), 0);
    }

    let (dst_w, dst_h) = compute_export_dims(src_w as u32, src_h as u32, rot_deg, req.short_side);
    let target_fps = req.target_fps.clamp(24, 120);
    let enc_mime_c = if req.codec_hevc { c"video/hevc" } else { c"video/avc" };
    let enc_label = if req.codec_hevc { "H.265/HEVC" } else { "H.264/AVC" };
    let bitrate_bps = ((req.bitrate_mbps.clamp(2, 200) as i64) * 1_000_000).min(i32::MAX as i64) as i32;
    let est_total = ((dur_us.max(100_000) as f64 / 1e6) * target_fps as f64).round().max(1.0) as u64;

    klog::log(
        KLevel::Info,
        "EXPORT",
        &format!(
            "START {enc_label} {}x{} @ {}fps {}Mbps (src {}x{} rot={})",
            dst_w, dst_h, target_fps, req.bitrate_mbps, src_w, src_h, rot_deg
        ),
    );

    // 2. Open Hardware Surface Encoder (checks device silicon limits honestly!)
    let enc = unsafe { (api.codec_create_encoder_by_type)(enc_mime_c.as_ptr()) };
    if enc.is_null() {
        unsafe {
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err(format!("Device has no {enc_label} encoder"));
    }
    let efmt = unsafe { (api.format_new)() };
    unsafe {
        (api.format_set_string)(efmt, c"mime".as_ptr(), enc_mime_c.as_ptr());
        (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
        (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
        (api.format_set_int32)(efmt, c"color-format".as_ptr(), COLOR_FORMAT_SURFACE);
        (api.format_set_int32)(efmt, c"bitrate".as_ptr(), bitrate_bps);
        (api.format_set_int32)(efmt, c"bitrate-mode".as_ptr(), 1); // VBR
        (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), target_fps as i32);
        (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
        (api.format_set_int32)(efmt, c"max-bframes".as_ptr(), 0);
        (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
    }
    let cfg_st = unsafe {
        (api.codec_configure)(
            enc,
            efmt,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            AMEDIACODEC_CONFIGURE_FLAG_ENCODE,
        )
    };
    unsafe { (api.format_delete)(efmt) };
    if cfg_st != 0 {
        unsafe {
            (api.codec_delete)(enc);
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err(format!(
            "SoC VPU rejected {enc_label} {}x{} @ {}fps (err={cfg_st}). Check Device Max Probe & try 1080p60.",
            dst_w, dst_h, target_fps
        ));
    }

    let mut enc_win: *mut c_void = core::ptr::null_mut();
    if unsafe { create_surf(enc, &mut enc_win) } != 0 || enc_win.is_null() {
        unsafe {
            (api.codec_delete)(enc);
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err("Encoder createInputSurface failed".to_string());
    }
    if unsafe { (api.codec_start)(enc) } != 0 {
        unsafe {
            if let Some(rel) = api.native_window_release { rel(enc_win); }
            (api.codec_delete)(enc);
            (api.format_delete)(v_fmt);
            (api.extractor_delete)(v_ext);
        }
        return Err("Encoder start failed".to_string());
    }

    // 3. Create Vulkan Export Renderer on Encoder Surface
    let mut vk_exp = match VulkanExportRenderer::new(enc_win, dst_w, dst_h) {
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

    // 4. Open Source Decoder (HW VPU first, SW c2.android fallback for 4K) -> AImageReader
    let mut reader: *mut c_void = core::ptr::null_mut();
    if unsafe {
        (api.image_reader_new_with_usage)(
            src_w.max(64),
            src_h.max(64),
            AIMAGE_FORMAT_PRIVATE,
            AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
            6,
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

    // 5. Optional Audio Passthrough Extractor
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
                        unsafe { let _ = (api.extractor_select_track)(ae, i); }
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

    let mut mux_started = false;
    let mut v_mux_track: usize = 0;
    let mut a_mux_track: Option<usize> = None;
    let mut aud_eos = a_ext.is_null();
    let mut aud_buf = vec![0u8; 64 * 1024];
    let mut pts_fifo: VecDeque<i64> = VecDeque::with_capacity(64);
    let mut last_v_pts: i64 = 0;
    let mut enc_frames: u64 = 0;
    let frame_step_us: i64 = (1_000_000 / target_fps as i64).max(8_333);
    let mut next_out_pts_us: i64 = 0;

    let mut drain_encoder = |mux_started: &mut bool,
                             v_mux_track: &mut usize,
                             a_mux_track: &mut Option<usize>,
                             aud_eos: &mut bool,
                             pts_fifo: &mut VecDeque<i64>,
                             last_v_pts: &mut i64,
                             timeout_us: i64|
     -> bool {
        let mut e_info = AMediaCodecBufferInfo::default();
        loop {
            let eout = unsafe { (api.codec_dequeue_output_buffer)(enc, &mut e_info, timeout_us) };
            if eout == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                let of = unsafe { (api.codec_get_output_format)(enc) };
                if !of.is_null() && !*mux_started {
                    let vt = unsafe { (api.muxer_add_track)(muxer, of) };
                    unsafe { (api.format_delete)(of); }
                    if vt >= 0 {
                        *v_mux_track = vt as usize;
                        if !a_fmt.is_null() {
                            let at = unsafe { (api.muxer_add_track)(muxer, a_fmt) };
                            if at >= 0 {
                                *a_mux_track = Some(at as usize);
                            }
                        }
                        if unsafe { (api.muxer_start)(muxer) } == 0 {
                            *mux_started = true;
                        }
                    }
                }
            } else if eout >= 0 {
                let is_cfg = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;
                let is_eos = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if *mux_started && !is_cfg && e_info.size > 0 {
                    let mut cap = 0usize;
                    let ptr = unsafe { (api.codec_get_output_buffer)(enc, eout as usize, &mut cap) };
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
                            let _ = (api.muxer_write_sample_data)(muxer, *v_mux_track, ptr.add(off), &wi);
                        }
                        // Interleave lossless audio samples up to current video PTS
                        if let Some(at) = *a_mux_track {
                            while !*aud_eos {
                                let apts = unsafe { (api.extractor_get_sample_time)(a_ext) };
                                if apts < 0 || apts > dur_us + 250_000 {
                                    *aud_eos = true;
                                    break;
                                }
                                if apts > pts + 100_000 {
                                    break;
                                }
                                let asz = unsafe {
                                    (api.extractor_read_sample_data)(a_ext, aud_buf.as_mut_ptr(), aud_buf.len())
                                };
                                if asz < 0 {
                                    *aud_eos = true;
                                    break;
                                }
                                let ai = AMediaCodecBufferInfo {
                                    offset: 0,
                                    size: asz as i32,
                                    presentation_time_us: apts,
                                    flags: 0,
                                };
                                unsafe {
                                    let _ = (api.muxer_write_sample_data)(muxer, at, aud_buf.as_ptr(), &ai);
                                    let _ = (api.extractor_advance)(a_ext);
                                }
                            }
                        }
                    }
                }
                unsafe {
                    let _ = (api.codec_release_output_buffer)(enc, eout as usize, false);
                }
                if is_eos {
                    return true;
                }
            } else {
                break;
            }
        }
        false
    };

    // 7. Main Transcode / Render Loop: Decode -> Vulkan Grade/3D/LUT/Wheels -> Encoder Surface -> Muxer
    let mut dec_in_eos = false;
    let mut dec_out_eos = false;
    let mut d_info = AMediaCodecBufferInfo::default();
    let mut render_err: Option<String> = None;

    while !dec_out_eos && !cancel.load(Ordering::Relaxed) && render_err.is_none() {
        for _ in 0..8 {
            if dec_in_eos { break; }
            let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 0) };
            if in_idx < 0 { break; }
            let mut cap = 0usize;
            let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 { break; }
            let sz = unsafe { (api.extractor_read_sample_data)(v_ext, ptr, cap) };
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
            let pts = unsafe { (api.extractor_get_sample_time)(v_ext) }.max(0) as u64;
            unsafe {
                let _ = (api.codec_queue_input_buffer)(dec, in_idx as usize, 0, sz as usize, pts, 0);
                let _ = (api.extractor_advance)(v_ext);
            }
        }

        let out_idx = unsafe { (api.codec_dequeue_output_buffer)(dec, &mut d_info, 3_000) };
        if out_idx >= 0 {
            let is_eos = (d_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
            let pts = d_info.presentation_time_us;
            // Exact cadence control: skip excess frames (e.g. 60->24/30) or repeat for higher FPS (60->120)
            let keep = d_info.size > 0 && (pts + (frame_step_us / 2) >= next_out_pts_us || enc_frames == 0);
            unsafe {
                let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, keep);
            }

            if keep {
                let mut img: *mut c_void = core::ptr::null_mut();
                for spin in 0..20 {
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
                        let arc_df = Arc::new(df);
                        let mut emitted_here = 0u32;
                        while next_out_pts_us <= pts + (frame_step_us / 2) || emitted_here == 0 {
                            if let Err(e) = vk_exp.render_and_present(Arc::clone(&arc_df), &req.fx) {
                                render_err = Some(e);
                                break;
                            }
                            pts_fifo.push_back(next_out_pts_us);
                            next_out_pts_us += frame_step_us;
                            enc_frames += 1;
                            emitted_here += 1;
                            let _ = drain_encoder(
                                &mut mux_started,
                                &mut v_mux_track,
                                &mut a_mux_track,
                                &mut aud_eos,
                                &mut pts_fifo,
                                &mut last_v_pts,
                                0,
                            );
                            if emitted_here >= 5 {
                                break; // safety cap on cadence repeat
                            }
                        }

                        if enc_frames % 10 == 0 || enc_frames == 1 {
                            let elapsed = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e9;
                            let pct = ((pts.max(0) * 100) / dur_us.max(1)).clamp(1, 99) as u8;
                            if let Ok(mut g) = status.lock() {
                                g.pct = pct;
                                g.frames_done = enc_frames;
                                g.total_frames = est_total;
                                g.elapsed_sec = elapsed;
                                g.render_fps = enc_frames as f32 / elapsed.max(0.05);
                                g.message = format!(
                                    "Rendering {enc_label} {}x{} @ {}fps | {}% ({:.1} fps)",
                                    dst_w, dst_h, target_fps, pct, g.render_fps
                                );
                            }
                        }
                    } else {
                        unsafe { (api.image_delete)(img) };
                    }
                }
            }
            if is_eos {
                dec_out_eos = true;
            }
        } else if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER && dec_in_eos {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    // 8. Flush Vulkan -> Signal Encoder EOS -> Drain Video & Remaining Audio -> Stop Muxer
    vk_exp.wait_idle_and_release_frames();
    if render_err.is_none() && !cancel.load(Ordering::Relaxed) {
        unsafe { let _ = sig_eos(enc); }
        for _ in 0..150 {
            if drain_encoder(
                &mut mux_started,
                &mut v_mux_track,
                &mut a_mux_track,
                &mut aud_eos,
                &mut pts_fifo,
                &mut last_v_pts,
                5_000,
            ) {
                break;
            }
        }
        // Flush tail audio samples
        if mux_started {
            if let Some(at) = a_mux_track {
                while !aud_eos {
                    let apts = unsafe { (api.extractor_get_sample_time)(a_ext) };
                    if apts < 0 || apts > dur_us + 250_000 { break; }
                    let asz = unsafe {
                        (api.extractor_read_sample_data)(a_ext, aud_buf.as_mut_ptr(), aud_buf.len())
                    };
                    if asz < 0 { break; }
                    let ai = AMediaCodecBufferInfo {
                        offset: 0,
                        size: asz as i32,
                        presentation_time_us: apts,
                        flags: 0,
                    };
                    unsafe {
                        let _ = (api.muxer_write_sample_data)(muxer, at, aud_buf.as_ptr(), &ai);
                        let _ = (api.extractor_advance)(a_ext);
                    }
                }
            }
        }
    }

    // Strict RAII cleanup order: drop VulkanExportRenderer BEFORE deleting AImageReader & Encoder Surface!
    drop(vk_exp);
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

    if let Some(e) = render_err {
        return Err(e);
    }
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
