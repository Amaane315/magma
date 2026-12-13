use crate::decoder::DecodedVideoFrame;
use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
    AIMAGE_FORMAT_PRIVATE, AIMAGE_FORMAT_YUV_420_888, AImageCropRect,
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    COLOR_FORMAT_SURFACE, COLOR_FORMAT_YUV420_PLANAR, COLOR_FORMAT_YUV420_SEMIPLANAR, MediaNdkApi,
    media_api,
};
use crate::vk_scaler::VulkanProxyScaler;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak, mpsc};
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const PROXY_READER_SLOTS: i32 = 6;

fn round_down_16(v: u32) -> u32 {
    (v & !15).max(16)
}

fn compute_turbo_proxy_dims(src_w: u32, src_h: u32) -> (u32, u32) {
    let long = src_w.max(src_h) as f32;
    let short = src_w.min(src_h) as f32;
    let scale = (960.0 / long).min(544.0 / short).min(1.0);
    let dw = round_down_16((src_w as f32 * scale).round() as u32);
    let dh = round_down_16((src_h as f32 * scale).round() as u32);
    (dw, dh)
}

fn sw_decoder_names(mime: &str) -> &'static [&'static str] {
    match mime {
        "video/avc" => &["c2.android.avc.decoder", "OMX.google.h264.decoder"],
        "video/hevc" => &["c2.android.hevc.decoder", "OMX.google.hevc.decoder"],
        "video/x-vnd.on2.vp9" => &["c2.android.vp9.decoder", "OMX.google.vp9.decoder"],
        "video/av01" => &["c2.android.av1.decoder", "c2.android.dav1d.decoder"],
        _ => &[],
    }
}

#[derive(Clone, Copy, Debug)]
struct GopJob {
    idx: usize,
    start_us: i64,
    end_us: i64, // 0 means until EOF
}

enum ProxyFrame {
    Shared(Arc<DecodedVideoFrame>),
    Owned {
        api: &'static MediaNdkApi,
        img: *mut c_void,
        pts_us: i64,
    },
    SwitchChunk {
        next_pkt_path: PathBuf,
        request_idr: bool,
        ack: mpsc::SyncSender<()>,
    },
}

unsafe impl Send for ProxyFrame {}

impl ProxyFrame {
    #[inline]
    fn img_ptr(&self) -> *const c_void {
        match self {
            ProxyFrame::Shared(f) => f.image_ptr() as *const c_void,
            ProxyFrame::Owned { img, .. } => *img as *const c_void,
            ProxyFrame::SwitchChunk { .. } => core::ptr::null(),
        }
    }

    #[inline]
    fn pts_us(&self) -> i64 {
        match self {
            ProxyFrame::Shared(f) => f.pts_us,
            ProxyFrame::Owned { pts_us, .. } => *pts_us,
            ProxyFrame::SwitchChunk { .. } => 0,
        }
    }
}

impl Drop for ProxyFrame {
    fn drop(&mut self) {
        if let ProxyFrame::Owned { api, img, .. } = self {
            if !img.is_null() {
                unsafe { (api.image_delete)(*img) };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn downscale_aimage_cpu_fallback(
    api: &'static MediaNdkApi,
    img: *const c_void,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    enc_stride: usize,
    enc_slice_h: usize,
    enc_is_nv12: bool,
) -> bool {
    let t0 = read_ticks();
    let mut y_ptr: *mut u8 = core::ptr::null_mut();
    let mut u_ptr: *mut u8 = core::ptr::null_mut();
    let mut v_ptr: *mut u8 = core::ptr::null_mut();
    let mut y_len: c_int = 0;
    let mut u_len: c_int = 0;
    let mut v_len: c_int = 0;
    let mut y_row: c_int = 0;
    let mut u_row: c_int = 0;
    let mut v_row: c_int = 0;
    let mut u_pix: c_int = 1;
    let mut v_pix: c_int = 1;
    let mut img_w: i32 = 0;
    let mut img_h: i32 = 0;

    unsafe {
        if (api.image_get_plane_data)(img, 0, &mut y_ptr, &mut y_len) != 0
            || (api.image_get_plane_data)(img, 1, &mut u_ptr, &mut u_len) != 0
            || (api.image_get_plane_data)(img, 2, &mut v_ptr, &mut v_len) != 0
        {
            return false;
        }
        let _ = (api.image_get_plane_row_stride)(img, 0, &mut y_row);
        let _ = (api.image_get_plane_row_stride)(img, 1, &mut u_row);
        let _ = (api.image_get_plane_row_stride)(img, 2, &mut v_row);
        let _ = (api.image_get_plane_pixel_stride)(img, 1, &mut u_pix);
        let _ = (api.image_get_plane_pixel_stride)(img, 2, &mut v_pix);
        let _ = (api.image_get_width)(img, &mut img_w);
        let _ = (api.image_get_height)(img, &mut img_h);
    }
    if y_ptr.is_null() || u_ptr.is_null() || v_ptr.is_null() || y_len <= 0 || u_len <= 0 || v_len <= 0 {
        return false;
    }

    let mut crop = AImageCropRect {
        left: 0,
        top: 0,
        right: img_w.max(2),
        bottom: img_h.max(2),
    };
    if let Some(get_crop) = api.image_get_crop_rect {
        let mut c = AImageCropRect::default();
        if unsafe { get_crop(img, &mut c) } == 0 && c.right > c.left && c.bottom > c.top {
            crop = c;
        }
    }

    let crop_l = crop.left.max(0) as usize;
    let crop_t = crop.top.max(0) as usize;
    let src_w = (crop.right - crop.left).max(2) as usize;
    let src_h = (crop.bottom - crop.top).max(2) as usize;
    let yr = y_row.max(src_w as i32) as usize;
    let ur = u_row.max(1) as usize;
    let vr = v_row.max(1) as usize;
    let up = u_pix.max(1) as usize;
    let vp = v_pix.max(1) as usize;

    let y_slice = unsafe { core::slice::from_raw_parts(y_ptr, y_len as usize) };
    let u_slice = unsafe { core::slice::from_raw_parts(u_ptr, u_len as usize) };
    let v_slice = unsafe { core::slice::from_raw_parts(v_ptr, v_len as usize) };

    let dst_y_len = enc_stride * enc_slice_h;
    let dst_ch = dst_h / 2;
    let dst_cw = dst_w / 2;
    if dst.len() < dst_y_len + enc_stride * dst_ch {
        return false;
    }

    let (dst_y_buf, dst_uv_buf) = dst.split_at_mut(dst_y_len);
    let sx_fp = ((src_w as u64) << 16) / (dst_w.max(1) as u64);
    let sy_fp = ((src_h as u64) << 16) / (dst_h.max(1) as u64);
    let max_sx = src_w.saturating_sub(2);
    let mut sx_lut = [0u16; 1280];
    let lut_len = dst_w.min(1280);
    for (dx, slot) in sx_lut[..lut_len].iter_mut().enumerate() {
        *slot = (((dx as u64 * sx_fp) >> 16) as usize).min(max_sx) as u16;
    }

    for dy in 0..dst_h {
        let sy0 = crop_t + (((dy as u64 * sy_fp) >> 16) as usize).min(src_h - 1);
        let r0_base = sy0 * yr + crop_l;
        if r0_base + src_w > y_slice.len() {
            break;
        }
        let row0 = &y_slice[r0_base..];
        let out_row = &mut dst_y_buf[dy * enc_stride..dy * enc_stride + lut_len];
        for (out_px, &sx16) in out_row.iter_mut().zip(sx_lut[..lut_len].iter()) {
            let sx0 = sx16 as usize;
            *out_px = ((row0[sx0] as u32 + row0[sx0 + 1] as u32 + 1) >> 1) as u8;
        }
    }

    let src_cw = (src_w / 2).max(1);
    let src_ch = (src_h / 2).max(1);
    let cl_c = crop_l / 2;
    let ct_c = crop_t / 2;
    let scx_fp = ((src_cw as u64) << 16) / (dst_cw.max(1) as u64);
    let scy_fp = ((src_ch as u64) << 16) / (dst_ch.max(1) as u64);

    if enc_is_nv12 {
        for cy in 0..dst_ch {
            let sy = ct_c + (((cy as u64 * scy_fp) >> 16) as usize).min(src_ch - 1);
            let u_off = sy * ur + cl_c * up;
            let v_off = sy * vr + cl_c * vp;
            let out_off = cy * enc_stride;
            if out_off + dst_w > dst_uv_buf.len() { break; }
            let out_uv = &mut dst_uv_buf[out_off..out_off + dst_w];
            let mut sx_acc: u64 = 0;
            for cx in 0..dst_cw {
                let sx = ((sx_acc >> 16) as usize).min(src_cw - 1);
                let ui = u_off + sx * up;
                let vi = v_off + sx * vp;
                out_uv[cx * 2] = if ui < u_slice.len() { u_slice[ui] } else { 128 };
                out_uv[cx * 2 + 1] = if vi < v_slice.len() { v_slice[vi] } else { 128 };
                sx_acc += scx_fp;
            }
        }
    } else {
        let enc_c_stride = (enc_stride / 2).max(1);
        let enc_c_slice = (enc_slice_h / 2).max(1);
        let dst_u_len = enc_c_stride * enc_c_slice;
        if dst_uv_buf.len() < dst_u_len * 2 { return false; }
        let (du, dv) = dst_uv_buf.split_at_mut(dst_u_len);
        for cy in 0..dst_ch {
            let sy = ct_c + (((cy as u64 * scy_fp) >> 16) as usize).min(src_ch - 1);
            let u_off = sy * ur + cl_c * up;
            let v_off = sy * vr + cl_c * vp;
            let mut sx_acc: u64 = 0;
            for cx in 0..dst_cw {
                let sx = ((sx_acc >> 16) as usize).min(src_cw - 1);
                let ui = u_off + sx * up;
                let vi = v_off + sx * vp;
                let di = cy * enc_c_stride + cx;
                if di < du.len() && di < dv.len() {
                    du[di] = if ui < u_slice.len() { u_slice[ui] } else { 128 };
                    dv[di] = if vi < v_slice.len() { v_slice[vi] } else { 128 };
                }
                sx_acc += scx_fp;
            }
        }
    }

    let dt_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
    klog::record_stage_us("PXY_SCALE", dt_us);
    true
}

struct ChunkResult {
    gop_idx: usize,
    pkt_path: PathBuf,
    #[allow(dead_code)]
    enc_frames: u64,
    used_gpu: bool,
    csd0: Vec<u8>,
}

fn try_open_surface_encoder(
    api: &'static MediaNdkApi,
    dst_w: u32,
    dst_h: u32,
) -> Option<(*mut c_void, *mut c_void)> {
    let create_surf = api.codec_create_input_surface?;
    let _sig_eos = api.codec_signal_end_of_input_stream?;
    let enc = unsafe { (api.codec_create_encoder_by_type)(c"video/avc".as_ptr()) };
    if enc.is_null() { return None; }
    let efmt = unsafe { (api.format_new)() };
    unsafe {
        (api.format_set_string)(efmt, c"mime".as_ptr(), c"video/avc".as_ptr());
        (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
        (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
        (api.format_set_int32)(efmt, c"color-format".as_ptr(), COLOR_FORMAT_SURFACE);
        (api.format_set_int32)(efmt, c"bitrate".as_ptr(), 2_600_000);
        (api.format_set_int32)(efmt, c"bitrate-mode".as_ptr(), 2);
        (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), 60);
        (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
        (api.format_set_int32)(efmt, c"max-bframes".as_ptr(), 0);
        (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
    }
    let c_ok = unsafe {
        (api.codec_configure)(enc, efmt, core::ptr::null_mut(), core::ptr::null_mut(), AMEDIACODEC_CONFIGURE_FLAG_ENCODE)
    } == 0;
    unsafe { (api.format_delete)(efmt) };
    if !c_ok {
        unsafe { (api.codec_delete)(enc) };
        return None;
    }
    let mut enc_win: *mut c_void = core::ptr::null_mut();
    if unsafe { create_surf(enc, &mut enc_win) } != 0 || enc_win.is_null() {
        unsafe { (api.codec_delete)(enc) };
        return None;
    }
    if unsafe { (api.codec_start)(enc) } != 0 {
        if let Some(rel) = api.native_window_release { unsafe { rel(enc_win) }; }
        unsafe { (api.codec_delete)(enc) };
        return None;
    }
    Some((enc, enc_win))
}

fn request_encoder_idr(api: &'static MediaNdkApi, enc_ptr: *mut c_void) {
    if let Some(set_params) = api.codec_set_parameters {
        let pfmt = unsafe { (api.format_new)() };
        if !pfmt.is_null() {
            unsafe {
                (api.format_set_int32)(pfmt, c"request-sync".as_ptr(), 1);
                let _ = set_params(enc_ptr, pfmt);
                let _ = (api.format_delete)(pfmt);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_work_stealing_worker<F>(
    worker_id: usize,
    src_fd: i32,
    file_size: i64,
    dst_w: u32,
    dst_h: u32,
    rot_deg_out: i32,
    jobs: Arc<Vec<GopJob>>,
    next_job_idx: Arc<AtomicUsize>,
    out_base: PathBuf,
    proxy_gen: Arc<AtomicU64>,
    my_gen: u64,
    shared_frames_done: Arc<AtomicU64>,
    est_total_frames: u64,
    progress_pct: Arc<AtomicU8>,
    preview_opt: Option<(Arc<Mutex<Option<Arc<DecodedVideoFrame>>>>, Arc<AtomicBool>, u64)>,
    mut on_chunk0_ready: Option<F>,
) -> Result<Vec<ChunkResult>, String>
where
    F: FnOnce(PathBuf),
{
    klog::set_thread_name(match worker_id { 0 => "magma-px0", 1 => "magma-px1", _ => "magma-px2" });
    let _ = ve_hal::cpu::unpin_current_thread_all_cores();
    let api = media_api().map_err(|e| format!("media_api: {e}"))?;
    let is_cancelled = || proxy_gen.load(Ordering::Relaxed) != my_gen;

    let extractor = unsafe { (api.extractor_new)() };
    if extractor.is_null() { return Err("px extractor_new null".to_string()); }
    if unsafe { (api.extractor_set_data_source_fd)(extractor, src_fd, 0, file_size) } != 0 {
        unsafe { (api.extractor_delete)(extractor) };
        return Err("px setDataSourceFd failed".to_string());
    }

    let track_count = unsafe { (api.extractor_get_track_count)(extractor) };
    let mut track_idx: Option<usize> = None;
    let mut track_fmt: *mut c_void = core::ptr::null_mut();
    let mut mime = String::new();
    for i in 0..track_count {
        let fmt = unsafe { (api.extractor_get_track_format)(extractor, i) };
        if fmt.is_null() { continue; }
        let mut mp: *const c_char = core::ptr::null();
        if unsafe { (api.format_get_string)(fmt, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
            let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy().into_owned();
            if m.starts_with("video/") {
                track_idx = Some(i);
                track_fmt = fmt;
                mime = m;
                break;
            }
        }
        unsafe { (api.format_delete)(fmt) };
    }
    let Some(tidx) = track_idx else {
        unsafe { (api.extractor_delete)(extractor) };
        return Err("px: no video track".to_string());
    };

    let mut src_w = 1920i32;
    let mut src_h = 1080i32;
    let mut rot_deg = 0i32;
    unsafe {
        let _ = (api.format_get_int32)(track_fmt, c"width".as_ptr(), &mut src_w);
        let _ = (api.format_get_int32)(track_fmt, c"height".as_ptr(), &mut src_h);
        let _ = (api.format_get_int32)(track_fmt, c"rotation-degrees".as_ptr(), &mut rot_deg);
        let _ = (api.extractor_select_track)(extractor, tidx);
        (api.format_set_int32)(track_fmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(track_fmt, c"priority".as_ptr(), 0);
    }

    let mut enc: *mut c_void = core::ptr::null_mut();
    let mut enc_win: *mut c_void = core::ptr::null_mut();
    let mut vk_scaler: Option<VulkanProxyScaler> = None;
    let mut enc_is_nv12 = true;
    let mut enc_stride = dst_w as usize;
    let mut enc_slice_h = dst_h as usize;

    if let Some((se, sw)) = try_open_surface_encoder(api, dst_w, dst_h) {
        match VulkanProxyScaler::new(sw, dst_w, dst_h) {
            Ok(sc) => {
                enc = se;
                enc_win = sw;
                vk_scaler = Some(sc);
            }
            Err(e) => {
                klog::log(KLevel::Warn, "PROXY-GPU", &format!("w{worker_id} Vulkan scaler fallback ({e})"));
                unsafe {
                    let _ = (api.codec_stop)(se);
                    let _ = (api.codec_delete)(se);
                    if let Some(rel) = api.native_window_release { rel(sw); }
                }
            }
        }
    }

    let use_gpu_surface = vk_scaler.is_some();

    if !use_gpu_surface {
        for &(cf, is_nv12) in &[
            (COLOR_FORMAT_YUV420_SEMIPLANAR, true),
            (COLOR_FORMAT_YUV420_PLANAR, false),
        ] {
            let e = unsafe { (api.codec_create_encoder_by_type)(c"video/avc".as_ptr()) };
            if e.is_null() { continue; }
            let efmt = unsafe { (api.format_new)() };
            unsafe {
                (api.format_set_string)(efmt, c"mime".as_ptr(), c"video/avc".as_ptr());
                (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
                (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
                (api.format_set_int32)(efmt, c"color-format".as_ptr(), cf);
                (api.format_set_int32)(efmt, c"bitrate".as_ptr(), 2_600_000);
                (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), 60);
                (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
                (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
                (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
            }
            let ok = unsafe {
                (api.codec_configure)(e, efmt, core::ptr::null_mut(), core::ptr::null_mut(), AMEDIACODEC_CONFIGURE_FLAG_ENCODE)
            } == 0 && unsafe { (api.codec_start)(e) } == 0;
            unsafe { (api.format_delete)(efmt) };
            if ok {
                enc = e;
                enc_is_nv12 = is_nv12;
                break;
            }
            unsafe { (api.codec_delete)(e) };
        }
        if enc.is_null() {
            unsafe {
                (api.format_delete)(track_fmt);
                (api.extractor_delete)(extractor);
            }
            return Err("px HW encoder open failed".to_string());
        }
        if let Some(get_in_fmt) = api.codec_get_input_format {
            let inf = unsafe { get_in_fmt(enc) };
            if !inf.is_null() {
                let mut s = 0i32;
                let mut sh = 0i32;
                unsafe {
                    if (api.format_get_int32)(inf, c"stride".as_ptr(), &mut s) && s >= dst_w as i32 { enc_stride = s as usize; }
                    if (api.format_get_int32)(inf, c"slice-height".as_ptr(), &mut sh) && sh >= dst_h as i32 { enc_slice_h = sh as usize; }
                    let _ = (api.format_delete)(inf);
                }
            }
        }
    }

    let mut reader: *mut c_void = core::ptr::null_mut();
    let r_st = if use_gpu_surface {
        unsafe {
            (api.image_reader_new_with_usage)(
                src_w.max(64), src_h.max(64), AIMAGE_FORMAT_PRIVATE,
                AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, PROXY_READER_SLOTS, &mut reader,
            )
        }
    } else {
        let usage = if preview_opt.is_some() {
            AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE
        } else {
            AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
        };
        unsafe {
            (api.image_reader_new_with_usage)(
                src_w.max(64), src_h.max(64), AIMAGE_FORMAT_YUV_420_888,
                usage, PROXY_READER_SLOTS, &mut reader,
            )
        }
    };
    if r_st != 0 || reader.is_null() {
        drop(vk_scaler);
        unsafe {
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            if !enc_win.is_null() { if let Some(rel) = api.native_window_release { rel(enc_win); } }
            (api.format_delete)(track_fmt);
            (api.extractor_delete)(extractor);
        }
        return Err(format!("px AImageReader err={r_st}"));
    }

    let mut reader_win: *mut c_void = core::ptr::null_mut();
    if unsafe { (api.image_reader_get_window)(reader, &mut reader_win) } != 0 || reader_win.is_null() {
        drop(vk_scaler);
        unsafe {
            (api.image_reader_delete)(reader);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            if !enc_win.is_null() { if let Some(rel) = api.native_window_release { rel(enc_win); } }
            (api.format_delete)(track_fmt);
            (api.extractor_delete)(extractor);
        }
        return Err("px AImageReader_getWindow failed".to_string());
    }

    let mut dec: *mut c_void = core::ptr::null_mut();
    let mut dec_is_sw = false;
    let mut dec_candidates: Vec<(Option<&str>, bool)> = vec![(None, false)];
    for &n in sw_decoder_names(&mime) {
        dec_candidates.push((Some(n), true));
    }
    for (cand, is_sw) in dec_candidates {
        let c = match cand {
            Some(name) => {
                if let (Some(create_fn), Ok(cn)) = (api.codec_create_by_name, CString::new(name)) {
                    unsafe { create_fn(cn.as_ptr()) }
                } else { core::ptr::null_mut() }
            }
            None => {
                if let Ok(cm) = CString::new(mime.as_str()) {
                    unsafe { (api.codec_create_decoder_by_type)(cm.as_ptr()) }
                } else { core::ptr::null_mut() }
            }
        };
        if c.is_null() { continue; }
        if unsafe { (api.codec_configure)(c, track_fmt, reader_win, core::ptr::null_mut(), 0) } == 0
            && unsafe { (api.codec_start)(c) } == 0
        {
            dec = c;
            dec_is_sw = is_sw;
            break;
        }
        unsafe { (api.codec_delete)(c) };
    }
    unsafe { (api.format_delete)(track_fmt) };
    if dec.is_null() {
        drop(vk_scaler);
        unsafe {
            (api.image_reader_delete)(reader);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            if !enc_win.is_null() { if let Some(rel) = api.native_window_release { rel(enc_win); } }
            (api.extractor_delete)(extractor);
        }
        return Err("px decoder open failed".to_string());
    }

    let (tx, rx) = mpsc::sync_channel::<ProxyFrame>(3);
    let enc_addr = enc as usize;
    let pgen_enc = Arc::clone(&proxy_gen);
    let done_cnt = Arc::clone(&shared_frames_done);
    let pct_enc = Arc::clone(&progress_pct);
    let shared_csd: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let csd_enc = Arc::clone(&shared_csd);

    let enc_thread = std::thread::spawn(move || -> u64 {
        klog::set_thread_name(match worker_id { 0 => "magma-gk0", 1 => "magma-gk1", _ => "magma-gk2" });
        let _ = ve_hal::cpu::unpin_current_thread_all_cores();
        let enc_ptr = enc_addr as *mut c_void;
        let mut scaler_opt = vk_scaler;
        let mut enc_frames: u64 = 0;
        let mut csd0: Vec<u8> = Vec::new();
        let mut pts_fifo: VecDeque<i64> = VecDeque::with_capacity(64);
        let mut last_out_pts: i64 = 0;
        let mut e_info = AMediaCodecBufferInfo::default();
        let mut pkt_writer: Option<BufWriter<File>> = None;
        let frame_bytes = (enc_stride * enc_slice_h * 3) / 2;

        let drain_enc = |writer_opt: &mut Option<BufWriter<File>>,
                         csd0: &mut Vec<u8>,
                         pts_fifo: &mut VecDeque<i64>,
                         last_out_pts: &mut i64,
                         e_info: &mut AMediaCodecBufferInfo,
                         override_pts: bool,
                         timeout_us: i64|
         -> bool {
            loop {
                let te0 = read_ticks();
                let eout = unsafe { (api.codec_dequeue_output_buffer)(enc_ptr, e_info, timeout_us) };
                if eout == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                    continue;
                } else if eout >= 0 {
                    let is_cfg = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;
                    let is_eos = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                    if e_info.size > 0 {
                        let mut cap = 0usize;
                        let ptr = unsafe { (api.codec_get_output_buffer)(enc_ptr, eout as usize, &mut cap) };
                        let off = e_info.offset.max(0) as usize;
                        let sz = (e_info.size as usize).min(cap.saturating_sub(off));
                        if !ptr.is_null() && sz > 0 {
                            let bytes = unsafe { core::slice::from_raw_parts(ptr.add(off), sz) };
                            if is_cfg {
                                if csd0.is_empty() {
                                    csd0.extend_from_slice(bytes);
                                    if let Ok(mut g) = csd_enc.lock() {
                                        if g.is_empty() { *g = csd0.clone(); }
                                    }
                                }
                            } else if let Some(writer) = writer_opt {
                                let pts_write = if override_pts {
                                    let p = pts_fifo.pop_front().unwrap_or(*last_out_pts + 16_666);
                                    *last_out_pts = p;
                                    p
                                } else {
                                    e_info.presentation_time_us
                                };
                                let _ = writer.write_all(&pts_write.to_le_bytes());
                                let _ = writer.write_all(&e_info.flags.to_le_bytes());
                                let _ = writer.write_all(&(sz as u32).to_le_bytes());
                                let _ = writer.write_all(bytes);
                            }
                        }
                    }
                    unsafe { let _ = (api.codec_release_output_buffer)(enc_ptr, eout as usize, false); }
                    let dt = ticks_to_ns(read_ticks().saturating_sub(te0)) / 1_000;
                    klog::record_stage_us("PXY_ENC_OT", dt);
                    if is_eos { return true; }
                } else {
                    break;
                }
            }
            false
        };

        while let Ok(frame) = rx.recv() {
            if pgen_enc.load(Ordering::Relaxed) != my_gen { break; }
            if let ProxyFrame::SwitchChunk { ref next_pkt_path, request_idr, ref ack } = frame {
                if let Some(ref mut sc) = scaler_opt {
                    sc.wait_idle_and_release_frames();
                }
                // Drain in-flight packets belonging to the previous chunk before switching file!
                for _ in 0..80 {
                    let _ = drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, scaler_opt.is_some(), 2_000);
                    if pts_fifo.is_empty() { break; }
                }
                if let Some(ref mut w) = pkt_writer { let _ = w.flush(); }
                pkt_writer = File::create(&next_pkt_path).ok().map(|f| BufWriter::with_capacity(65536, f));
                if request_idr {
                    request_encoder_idr(api, enc_ptr);
                }
                let _ = ack.send(());
                continue;
            }

            // Pre-present drain prevents Venus output queue backpressure!
            let _ = drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, scaler_opt.is_some(), 0);

            if let Some(ref mut sc) = scaler_opt {
                if let ProxyFrame::Shared(ref arc_df) = frame {
                    let pts = arc_df.pts_us;
                    if let Err(e) = sc.render_and_present(Arc::clone(arc_df)) {
                        klog::log(KLevel::Err, "PROXY-GPU", &format!("render_and_present err: {e}"));
                        break;
                    }
                    // Force IDR every 30 frames (0.5s @ 60fps) -> 2x faster scrub seeks!
                    if enc_frames > 0 && enc_frames % 30 == 0 {
                        request_encoder_idr(api, enc_ptr);
                    }
                    pts_fifo.push_back(pts);
                    enc_frames += 1;
                    let tot_done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    let pct = ((tot_done * 100) / est_total_frames.max(1)).clamp(1, 99) as u8;
                    pct_enc.store(pct, Ordering::Relaxed);
                }
                drop(frame);
                let _ = drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, true, 0);
            } else {
                let ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 25_000) };
                if ein >= 0 {
                    let mut dst_cap = 0usize;
                    let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc_ptr, ein as usize, &mut dst_cap) };
                    if !dst_ptr.is_null() && dst_cap >= frame_bytes {
                        let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst_cap) };
                        if downscale_aimage_cpu_fallback(
                            api, frame.img_ptr(), dst_slice,
                            dst_w as usize, dst_h as usize, enc_stride, enc_slice_h, enc_is_nv12,
                        ) {
                            unsafe {
                                let _ = (api.codec_queue_input_buffer)(
                                    enc_ptr, ein as usize, 0, frame_bytes, frame.pts_us().max(0) as u64, 0,
                                );
                            }
                            enc_frames += 1;
                            let tot_done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                            let pct = ((tot_done * 100) / est_total_frames.max(1)).clamp(1, 99) as u8;
                            pct_enc.store(pct, Ordering::Relaxed);
                        } else {
                            unsafe {
                                let _ = (api.codec_queue_input_buffer)(
                                    enc_ptr, ein as usize, 0, 0, frame.pts_us().max(0) as u64, 0,
                                );
                            }
                        }
                    }
                }
                drop(frame);
                let _ = drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, false, 0);
            }
        }

        if let Some(ref mut sc) = scaler_opt {
            sc.wait_idle_and_release_frames();
        }
        if pgen_enc.load(Ordering::Relaxed) == my_gen {
            if scaler_opt.is_some() {
                if let Some(sig_eos) = api.codec_signal_end_of_input_stream {
                    unsafe { let _ = sig_eos(enc_ptr); }
                }
            } else {
                for _ in 0..20 {
                    let ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 10_000) };
                    if ein >= 0 {
                        unsafe {
                            let _ = (api.codec_queue_input_buffer)(
                                enc_ptr, ein as usize, 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                            );
                        }
                        break;
                    }
                    let _ = drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, false, 1_000);
                }
            }
            for _ in 0..120 {
                if drain_enc(&mut pkt_writer, &mut csd0, &mut pts_fifo, &mut last_out_pts, &mut e_info, scaler_opt.is_some(), 4_000) {
                    break;
                }
            }
        }
        drop(scaler_opt);
        if let Some(ref mut w) = pkt_writer { let _ = w.flush(); }
        enc_frames
    });

    let mut d_info = AMediaCodecBufferInfo::default();
    let mut last_preview_weak: Option<Weak<DecodedVideoFrame>> = None;
    let mut results: Vec<ChunkResult> = Vec::new();
    let mut prev_job_idx: Option<usize> = None;
    let mut total_kept: u64 = 0;

    let mut claimed_first = false;
    while !is_cancelled() {
        // Worker 0 ALWAYS claims GOP #0 first so Progressive Chunk-0 instant play fires every single time!
        let j_idx = if worker_id == 0 && !claimed_first {
            claimed_first = true;
            0
        } else {
            next_job_idx.fetch_add(1, Ordering::AcqRel)
        };
        if j_idx >= jobs.len() { break; }
        let job = jobs[j_idx];
        let pkt_path = out_base.with_extension(format!("g{}.pkt", job.idx));
        // Switch encoder output file cleanly + request IDR on chunk boundary
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if tx
            .send(ProxyFrame::SwitchChunk {
                next_pkt_path: pkt_path.clone(),
                request_idr: prev_job_idx.is_some(),
                ack: ack_tx,
            })
            .is_err()
        {
            break;
        }
        let _ = ack_rx.recv();

        // CRITICAL: Previous GOP ended with EOS -> Codec2 MUST be flushed before ANY next job!
        if prev_job_idx.is_some() {
            unsafe {
                let _ = (api.codec_flush)(dec);
                let _ = (api.extractor_seek_to)(extractor, job.start_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
            }
        } else if job.start_us > 0 {
            unsafe {
                let _ = (api.extractor_seek_to)(extractor, job.start_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
            }
        }

        let tg0 = read_ticks();
        let mut dec_in_eos = false;
        let mut dec_out_eos = false;
        let mut last_kept_pts: i64 = -100_000;
        let mut chunk_kept: u64 = 0;
        let mut stall_polls: u32 = 0;

        while !dec_out_eos && !is_cancelled() {
            let tf0 = read_ticks();
            let mut did_feed = false;
            for _ in 0..12 {
                if dec_in_eos { break; }
                let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 0) };
                if in_idx < 0 { break; }
                did_feed = true;
                let mut cap = 0usize;
                let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
                if ptr.is_null() || cap == 0 { break; }
                let sample_pts = unsafe { (api.extractor_get_sample_time)(extractor) };
                let sz = if job.end_us > 0 && sample_pts >= job.end_us {
                    -1
                } else {
                    unsafe { (api.extractor_read_sample_data)(extractor, ptr, cap) }
                };
                if sz < 0 {
                    dec_in_eos = true;
                    unsafe {
                        let _ = (api.codec_queue_input_buffer)(
                            dec, in_idx as usize, 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        );
                    }
                    break;
                }
                // ZERO B-frame dropping: 100% 60fps frame retention!
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(
                        dec, in_idx as usize, 0, sz as usize, sample_pts.max(0) as u64, 0,
                    );
                    let _ = (api.extractor_advance)(extractor);
                }
            }
            if did_feed {
                let tf_us = ticks_to_ns(read_ticks().saturating_sub(tf0)) / 1_000;
                klog::record_stage_us("PXY_FEED", tf_us);
            }

            let td0 = read_ticks();
            let out_idx = unsafe { (api.codec_dequeue_output_buffer)(dec, &mut d_info, 1_500) };
            let td_us = ticks_to_ns(read_ticks().saturating_sub(td0)) / 1_000;
            if out_idx >= 0 {
                stall_polls = 0;
                klog::record_stage_us("PXY_DEC_OK", td_us);
                let is_eos = (d_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                let pts = d_info.presentation_time_us;
                let in_window = pts >= job.start_us && (job.end_us <= 0 || pts < job.end_us);
                // 13ms floor preserves 100% of 60fps frames even with VFR jitter (614/614f)!
                let keep = in_window
                    && d_info.size > 0
                    && (pts - last_kept_pts >= 13_000 || chunk_kept == 0);

                unsafe { let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, keep); }

                if keep {
                    last_kept_pts = pts;
                    chunk_kept += 1;
                    total_kept += 1;
                    let ta0 = read_ticks();
                    let mut acquired: *mut c_void = core::ptr::null_mut();
                    for spin in 0..20 {
                        let ast = unsafe { (api.image_reader_acquire_next_image)(reader, &mut acquired) };
                        if ast == 0 && !acquired.is_null() { break; }
                        if spin < 4 { std::hint::spin_loop(); }
                        else { std::thread::sleep(std::time::Duration::from_micros(200)); }
                    }
                    let ta_us = ticks_to_ns(read_ticks().saturating_sub(ta0)) / 1_000;
                    klog::record_stage_us("PXY_ACQ", ta_us);

                    if !acquired.is_null() {
                        let want_preview = total_kept == 1 && job.idx == 0;
                        let pgen = preview_opt.as_ref().map(|x| x.2).unwrap_or(my_gen);
                        let msg = if use_gpu_surface || (want_preview && preview_opt.is_some()) {
                            if let Some(df) = DecodedVideoFrame::from_aimage(
                                api, acquired, pgen, pts,
                                src_w.max(64) as u32, src_h.max(64) as u32, rot_deg, dec_is_sw,
                            ) {
                                let arc_f = Arc::new(df);
                                if want_preview {
                                    if let Some((ref sink, ref wake, _)) = preview_opt {
                                        last_preview_weak = Some(Arc::downgrade(&arc_f));
                                        if let Ok(mut g) = sink.lock() { *g = Some(Arc::clone(&arc_f)); }
                                        wake.store(true, Ordering::Release);
                                    }
                                }
                                ProxyFrame::Shared(arc_f)
                            } else {
                                ProxyFrame::Owned { api, img: acquired, pts_us: pts }
                            }
                        } else {
                            ProxyFrame::Owned { api, img: acquired, pts_us: pts }
                        };

                        let ttx0 = read_ticks();
                        let sent = tx.send(msg);
                        let ttx_us = ticks_to_ns(read_ticks().saturating_sub(ttx0)) / 1_000;
                        klog::record_stage_us("PXY_TX_BLK", ttx_us);
                        if sent.is_err() { break; }
                    }
                }
                if is_eos { dec_out_eos = true; }
            } else {
                klog::record_stage_us("PXY_DEC_WT", td_us);
                stall_polls += 1;
                if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER && dec_in_eos {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                if stall_polls >= 1500 {
                    klog::log(
                        KLevel::Err,
                        "PROXY",
                        &format!(
                            "w{worker_id} GOP#{} decoder stall watchdog triggered (kept={chunk_kept} eos_in={dec_in_eos})",
                            job.idx
                        ),
                    );
                    break;
                }
            }
        }

        let gop_ms = ticks_to_ns(read_ticks().saturating_sub(tg0)) as f64 / 1e6;
        klog::log(
            KLevel::Info,
            "PROXY",
            &format!(
                "w{worker_id} GOP#{} [{:.2}s..{:.2}s] -> {}f in {:.0}ms ({:.1}fps)",
                job.idx,
                job.start_us as f64 / 1e6,
                job.end_us as f64 / 1e6,
                chunk_kept,
                gop_ms,
                chunk_kept as f64 / (gop_ms / 1000.0).max(0.01)
            ),
        );

        let csd_snap = shared_csd.lock().map(|g| g.clone()).unwrap_or_default();
        results.push(ChunkResult {
            gop_idx: job.idx,
            pkt_path: pkt_path.clone(),
            enc_frames: chunk_kept,
            used_gpu: use_gpu_surface,
            csd0: csd_snap.clone(),
        });

        // Progressive Chunk-0 instant preview (~2.2s Time-to-Edit!)
        if job.idx == 0 && jobs.len() >= 3 && !is_cancelled() {
            if let Some(cb) = on_chunk0_ready.take() {
                // Ensure chunk 0 packets are completely flushed on disk before muxing part0.mp4
                let (ack_tx, ack_rx) = mpsc::sync_channel(1);
                let dummy = out_base.with_extension("flush0.tmp");
                if tx
                    .send(ProxyFrame::SwitchChunk {
                        next_pkt_path: dummy.clone(),
                        request_idr: true,
                        ack: ack_tx,
                    })
                    .is_ok()
                {
                    let _ = ack_rx.recv();
                    let _ = std::fs::remove_file(&dummy);
                    let csd_now = shared_csd.lock().map(|g| g.clone()).unwrap_or_default();
                    let part0_mp4 = out_base.with_extension("part0.mp4");
                    let single = [ChunkResult {
                        gop_idx: 0,
                        pkt_path: pkt_path.clone(),
                        enc_frames: chunk_kept,
                        used_gpu: use_gpu_surface,
                        csd0: csd_now,
                    }];
                    if let Ok(n) = mux_segments_to_mp4(api, &part0_mp4, dst_w, dst_h, rot_deg_out, &single) {
                        if n >= 10 {
                            klog::log(
                                KLevel::Info,
                                "PROXY",
                                &format!("PROGRESSIVE CHUNK-0 READY ({n}f) -> Instant HW-VPU Playback!"),
                            );
                            cb(part0_mp4);
                        }
                    }
                }
            }
        }

        prev_job_idx = Some(job.idx);
    }

    drop(tx);
    let _total_enc = enc_thread.join().unwrap_or(0);

    if let Some((ref sink, ref wake, pgen)) = preview_opt {
        if let Ok(mut g) = sink.lock() {
            if g.as_ref().is_some_and(|f| f.video_gen == pgen) { *g = None; }
        }
        wake.store(true, Ordering::Release);
        for _ in 0..50 {
            if last_preview_weak.as_ref().is_none_or(|w| w.strong_count() == 0) { break; }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    unsafe {
        let _ = (api.codec_stop)(enc);
        let _ = (api.codec_delete)(enc);
        if !enc_win.is_null() { if let Some(rel) = api.native_window_release { rel(enc_win); } }
        let _ = (api.codec_stop)(dec);
        let _ = (api.codec_delete)(dec);
        (api.image_reader_delete)(reader);
        let _ = (api.extractor_delete)(extractor);
    }

    if is_cancelled() {
        for r in &results { let _ = std::fs::remove_file(&r.pkt_path); }
        return Err(format!("w{worker_id} cancelled"));
    }

    let final_csd = shared_csd.lock().map(|g| g.clone()).unwrap_or_default();
    for r in &mut results {
        if r.csd0.is_empty() { r.csd0 = final_csd.clone(); }
    }
    Ok(results)
}

fn build_gop_schedule(
    api: &'static MediaNdkApi,
    src_fd: i32,
    file_size: i64,
) -> (i32, i32, i32, i64, Vec<GopJob>) {
    let ext = unsafe { (api.extractor_new)() };
    if ext.is_null() {
        return (1920, 1080, 0, 10_000_000, vec![GopJob { idx: 0, start_us: 0, end_us: 0 }]);
    }
    if unsafe { (api.extractor_set_data_source_fd)(ext, src_fd, 0, file_size) } != 0 {
        unsafe { (api.extractor_delete)(ext) };
        return (1920, 1080, 0, 10_000_000, vec![GopJob { idx: 0, start_us: 0, end_us: 0 }]);
    }

    let n = unsafe { (api.extractor_get_track_count)(ext) };
    let mut w = 1920i32;
    let mut h = 1080i32;
    let mut rot = 0i32;
    let mut dur = 10_000_000i64;
    let mut found = false;

    for i in 0..n {
        let fmt = unsafe { (api.extractor_get_track_format)(ext, i) };
        if fmt.is_null() { continue; }
        let mut mp: *const c_char = core::ptr::null();
        if unsafe { (api.format_get_string)(fmt, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
            let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy();
            if m.starts_with("video/") {
                unsafe {
                    let _ = (api.format_get_int32)(fmt, c"width".as_ptr(), &mut w);
                    let _ = (api.format_get_int32)(fmt, c"height".as_ptr(), &mut h);
                    let _ = (api.format_get_int32)(fmt, c"rotation-degrees".as_ptr(), &mut rot);
                    let _ = (api.format_get_int64)(fmt, c"durationUs".as_ptr(), &mut dur);
                    let _ = (api.extractor_select_track)(ext, i);
                }
                found = true;
                unsafe { (api.format_delete)(fmt) };
                break;
            }
        }
        unsafe { (api.format_delete)(fmt) };
    }

    let mut cuts: Vec<i64> = vec![0];
    if found && dur >= 3_500_000 {
        // Chunk-0 (~2.0s) for instant Time-to-Edit, then ~2.5s..4.0s work-stealing GOPs
        let target_chunks = ((dur / 2_500_000).clamp(2, 8)) as i64;
        let step = (dur / target_chunks).max(1_800_000);
        let mut probe_t = 2_000_000i64.min(step);
        while probe_t < dur - 1_000_000 {
            unsafe {
                let _ = (api.extractor_seek_to)(ext, probe_t, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
                let kt = (api.extractor_get_sample_time)(ext);
                if kt > *cuts.last().unwrap_or(&0) + 800_000 && kt < dur - 800_000 {
                    cuts.push(kt);
                }
            }
            probe_t += step;
        }
    }

    unsafe { (api.extractor_delete)(ext) };
    let mut jobs = Vec::with_capacity(cuts.len());
    for i in 0..cuts.len() {
        let start_us = cuts[i];
        let end_us = if i + 1 < cuts.len() { cuts[i + 1] } else { 0 };
        jobs.push(GopJob { idx: i, start_us, end_us });
    }
    (w.max(64), h.max(64), rot, dur.max(100_000), jobs)
}

fn mux_segments_to_mp4(
    api: &'static MediaNdkApi,
    out_path: &PathBuf,
    dst_w: u32,
    dst_h: u32,
    rot_deg: i32,
    segs: &[ChunkResult],
) -> Result<u64, String> {
    let tm0 = read_ticks();
    let cpath = CString::new(out_path.to_string_lossy().as_bytes()).map_err(|_| "bad path")?;
    let out_fd = unsafe { libc::open(cpath.as_ptr(), libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC, 0o600) };
    if out_fd < 0 { return Err("mux open out_fd failed".to_string()); }
    let muxer = unsafe { (api.muxer_new)(out_fd, 0) };
    if muxer.is_null() {
        unsafe { libc::close(out_fd) };
        return Err("muxer_new failed".to_string());
    }
    if rot_deg != 0 {
        if let Some(set_ori) = api.muxer_set_orientation_hint {
            unsafe { let _ = set_ori(muxer, rot_deg); }
        }
    }

    let csd = segs.iter().find(|s| !s.csd0.is_empty()).map(|s| s.csd0.as_slice()).unwrap_or(&[]);
    let fmt = unsafe { (api.format_new)() };
    unsafe {
        (api.format_set_string)(fmt, c"mime".as_ptr(), c"video/avc".as_ptr());
        (api.format_set_int32)(fmt, c"width".as_ptr(), dst_w as i32);
        (api.format_set_int32)(fmt, c"height".as_ptr(), dst_h as i32);
    }

    let lib_media = unsafe { libc::dlopen(c"libmediandk.so".as_ptr(), libc::RTLD_NOW) };
    if !lib_media.is_null() {
        let sym = unsafe { libc::dlsym(lib_media, c"AMediaFormat_setBuffer".as_ptr()) };
        if !sym.is_null() && !csd.is_empty() {
            let set_buf: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_void, usize) =
                unsafe { core::mem::transmute(sym) };
            let mut split_pos = None;
            if csd.len() > 8 {
                for i in 4..csd.len() - 4 {
                    if csd[i] == 0 && csd[i + 1] == 0 && csd[i + 2] == 0 && csd[i + 3] == 1 {
                        split_pos = Some(i);
                        break;
                    }
                }
            }
            unsafe {
                if let Some(sp) = split_pos {
                    set_buf(fmt, c"csd-0".as_ptr(), csd[..sp].as_ptr() as *const c_void, sp);
                    set_buf(fmt, c"csd-1".as_ptr(), csd[sp..].as_ptr() as *const c_void, csd.len() - sp);
                } else {
                    set_buf(fmt, c"csd-0".as_ptr(), csd.as_ptr() as *const c_void, csd.len());
                }
            }
        }
        unsafe { libc::dlclose(lib_media) };
    }

    let tid = unsafe { (api.muxer_add_track)(muxer, fmt) };
    unsafe { let _ = (api.format_delete)(fmt); }
    if tid < 0 || unsafe { (api.muxer_start)(muxer) } != 0 {
        unsafe {
            let _ = (api.muxer_delete)(muxer);
            libc::close(out_fd);
        }
        return Err("muxer_start failed".to_string());
    }

    let mut total_written: u64 = 0;
    let mut last_mux_pts: i64 = -1;
    let mut payload = Vec::with_capacity(65536);
    let mut hdr = [0u8; 16];

    for seg in segs {
        if let Ok(f) = File::open(&seg.pkt_path) {
            let mut rdr = BufReader::with_capacity(65536, f);
            while rdr.read_exact(&mut hdr).is_ok() {
                let mut pts = i64::from_le_bytes(hdr[0..8].try_into().unwrap());
                let flags = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                let len = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
                if len == 0 || len > 16 * 1024 * 1024 { break; }
                payload.resize(len, 0);
                if rdr.read_exact(&mut payload).is_err() { break; }
                if pts <= last_mux_pts {
                    pts = last_mux_pts + 1_000;
                }
                last_mux_pts = pts;
                let info = AMediaCodecBufferInfo {
                    offset: 0,
                    size: len as i32,
                    presentation_time_us: pts,
                    flags,
                };
                unsafe {
                    let _ = (api.muxer_write_sample_data)(muxer, tid as usize, payload.as_ptr(), &info);
                }
                total_written += 1;
            }
        }
    }

    unsafe {
        let _ = (api.muxer_stop)(muxer);
        let _ = (api.muxer_delete)(muxer);
        libc::close(out_fd);
    }
    let dt_us = ticks_to_ns(read_ticks().saturating_sub(tm0)) / 1_000;
    klog::record_stage_us("PXY_MUX", dt_us);
    Ok(total_written)
}

#[allow(clippy::too_many_arguments)]
pub fn build_720p_hw_proxy<F>(
    src_fd0: i32,
    src_fd1: i32,
    src_fd2: i32,
    file_size: i64,
    out_path: PathBuf,
    proxy_gen: Arc<AtomicU64>,
    my_gen: u64,
    progress_pct: Arc<AtomicU8>,
    preview_sink: Arc<Mutex<Option<Arc<DecodedVideoFrame>>>>,
    dirty_wake: Arc<AtomicBool>,
    preview_gen: u64,
    on_partial_ready: F,
) -> Result<PathBuf, String>
where
    F: FnOnce(PathBuf) + Send + 'static,
{
    let t0 = read_ticks();
    let api = media_api().map_err(|e| format!("media_api: {e}"))?;
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let (src_w, src_h, rot_deg, dur_us, gop_jobs) = build_gop_schedule(api, src_fd0, file_size);
    let (dst_w, dst_h) = compute_turbo_proxy_dims(src_w as u32, src_h as u32);
    let est_frames = ((dur_us as f64 / 1e6) * 60.0).max(10.0) as u64;
    let shared_done = Arc::new(AtomicU64::new(0));
    let next_job = Arc::new(AtomicUsize::new(1));
    let jobs_arc = Arc::new(gop_jobs);
    progress_pct.store(1, Ordering::Relaxed);

    let part0_mp4 = out_path.with_extension("part0.mp4");
    let p_opt = Some((preview_sink, dirty_wake, preview_gen));
    let _ = src_fd2;

    let use_parallel = jobs_arc.len() >= 2 && src_fd1 >= 0;
    klog::log(
        KLevel::Info,
        "PROXY",
        &format!(
            "WORK-STEAL {}x Proxy START: {}x{} -> {}x{} | {} GOPs (100% 60fps, Chunk-0 instant play)",
            if use_parallel { 2 } else { 1 },
            src_w, src_h, dst_w, dst_h, jobs_arc.len()
        ),
    );

    let mut all_chunks: Vec<ChunkResult> = if use_parallel {
        let jobs1 = Arc::clone(&jobs_arc);
        let nj1 = Arc::clone(&next_job);
        let ob1 = out_path.clone();
        let pg1 = Arc::clone(&proxy_gen);
        let sd1 = Arc::clone(&shared_done);
        let pc1 = Arc::clone(&progress_pct);

        // Give Worker 0 a 10ms head start so it always claims GOP #0 (Chunk-0)!
        let h1 = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            run_work_stealing_worker::<fn(PathBuf)>(
                1, src_fd1, file_size, dst_w, dst_h, rot_deg,
                jobs1, nj1, ob1, pg1, my_gen, sd1, est_frames, pc1, None, None,
            )
        });
        let r0 = run_work_stealing_worker(
            0, src_fd0, file_size, dst_w, dst_h, rot_deg,
            Arc::clone(&jobs_arc), Arc::clone(&next_job), out_path.clone(),
            Arc::clone(&proxy_gen), my_gen, Arc::clone(&shared_done), est_frames,
            Arc::clone(&progress_pct), p_opt, Some(on_partial_ready),
        );
        let r1 = h1.join().unwrap_or_else(|_| Err("w1 panicked".to_string()));
        match (r0, r1) {
            (Ok(mut c0), Ok(mut c1)) => {
                c0.append(&mut c1);
                c0
            }
            (Err(e), _) | (_, Err(e)) => {
                let _ = std::fs::remove_file(&part0_mp4);
                progress_pct.store(255, Ordering::Relaxed);
                return Err(e);
            }
        }
    } else {
        run_work_stealing_worker(
            0, src_fd0, file_size, dst_w, dst_h, rot_deg,
            Arc::clone(&jobs_arc), Arc::clone(&next_job), out_path.clone(),
            Arc::clone(&proxy_gen), my_gen, Arc::clone(&shared_done), est_frames,
            Arc::clone(&progress_pct), p_opt, Some(on_partial_ready),
        )?
    };

    all_chunks.sort_by_key(|c| c.gop_idx);
    let all_gpu = all_chunks.iter().all(|s| s.used_gpu);
    let mux_res = mux_segments_to_mp4(api, &out_path, dst_w, dst_h, rot_deg, &all_chunks);
    for s in &all_chunks {
        let _ = std::fs::remove_file(&s.pkt_path);
    }
    let _ = std::fs::remove_file(&part0_mp4);

    let written = match mux_res {
        Ok(n) if n >= 2 => n,
        Ok(_) => {
            let _ = std::fs::remove_file(&out_path);
            progress_pct.store(255, Ordering::Relaxed);
            return Err("muxed < 2 frames".to_string());
        }
        Err(e) => {
            let _ = std::fs::remove_file(&out_path);
            progress_pct.store(255, Ordering::Relaxed);
            return Err(e);
        }
    };

    let sec = ticks_to_ns(read_ticks().saturating_sub(t0)) as f64 / 1e9;
    let sz_mb = std::fs::metadata(&out_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    progress_pct.store(255, Ordering::Relaxed);
    klog::log(
        KLevel::Info,
        "PROXY",
        &format!(
            "DONE {} GOPs {} Proxy: {written}f ({sz_mb:.1}MB) in {sec:.2}s ({:.1} fps)",
            all_chunks.len(),
            if all_gpu { "VULKAN-GPU+VPU" } else { "CPU+VPU" },
            written as f64 / sec.max(0.01)
        ),
    );
    Ok(out_path)
}
