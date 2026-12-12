use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, AIMAGE_FORMAT_YUV_420_888, AImageCropRect,
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMediaCodecBufferInfo, COLOR_FORMAT_YUV420_PLANAR,
    COLOR_FORMAT_YUV420_SEMIPLANAR, MediaNdkApi, media_api,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const PROXY_READER_SLOTS: i32 = 5;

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

struct ProxyAImage {
    api: &'static MediaNdkApi,
    img: *mut c_void,
    pts_us: i64,
}

unsafe impl Send for ProxyAImage {}

impl Drop for ProxyAImage {
    fn drop(&mut self) {
        if !self.img.is_null() {
            unsafe { (self.api.image_delete)(self.img) };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn downscale_aimage_to_encoder(
    api: &'static MediaNdkApi,
    img: *const c_void,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    enc_stride: usize,
    enc_slice_h: usize,
    enc_is_nv12: bool,
    log_once: &mut bool,
) -> bool {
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

    if !*log_once {
        *log_once = true;
        klog::log(
            KLevel::Info,
            "PROXY",
            &format!(
                "PlaneAudit src={}x{} crop={},{}..{},{} Y_r={} U_r={}/p={} V_r={}/p={} -> Enc {}x{} s={} sl={} nv12={}",
                img_w, img_h, crop_l, crop_t, crop.right, crop.bottom, yr, ur, up, vr, vp, dst_w, dst_h, enc_stride, enc_slice_h, enc_is_nv12
            ),
        );
    }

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

    for dy in 0..dst_h {
        let sy0 = crop_t + (((dy as u64 * sy_fp) >> 16) as usize).min(src_h - 1);
        let sy1 = (sy0 + 1).min(crop_t + src_h - 1);
        let r0_base = sy0 * yr + crop_l;
        let r1_base = sy1 * yr + crop_l;
        if r1_base + src_w > y_slice.len() {
            break;
        }
        let row0 = &y_slice[r0_base..];
        let row1 = &y_slice[r1_base..];
        let out_row = &mut dst_y_buf[dy * enc_stride..dy * enc_stride + dst_w];

        let mut sx_acc: u64 = 0;
        let max_sx = src_w.saturating_sub(2);
        for out_px in out_row.iter_mut() {
            let sx0 = ((sx_acc >> 16) as usize).min(max_sx);
            let sum = row0[sx0] as u32
                + row0[sx0 + 1] as u32
                + row1[sx0] as u32
                + row1[sx0 + 1] as u32;
            *out_px = ((sum + 2) >> 2) as u8;
            sx_acc += sx_fp;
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
            let u_row_off = sy * ur + cl_c * up;
            let v_row_off = sy * vr + cl_c * vp;
            let out_off = cy * enc_stride;
            if out_off + dst_w > dst_uv_buf.len() {
                break;
            }
            let out_uv = &mut dst_uv_buf[out_off..out_off + dst_w];
            let mut sx_acc: u64 = 0;
            for cx in 0..dst_cw {
                let sx = ((sx_acc >> 16) as usize).min(src_cw - 1);
                let ui = u_row_off + sx * up;
                let vi = v_row_off + sx * vp;
                out_uv[cx * 2] = if ui < u_slice.len() { u_slice[ui] } else { 128 };
                out_uv[cx * 2 + 1] = if vi < v_slice.len() { v_slice[vi] } else { 128 };
                sx_acc += scx_fp;
            }
        }
    } else {
        let enc_c_stride = (enc_stride / 2).max(1);
        let enc_c_slice = (enc_slice_h / 2).max(1);
        let dst_u_len = enc_c_stride * enc_c_slice;
        if dst_uv_buf.len() < dst_u_len * 2 {
            return false;
        }
        let (du, dv) = dst_uv_buf.split_at_mut(dst_u_len);
        for cy in 0..dst_ch {
            let sy = ct_c + (((cy as u64 * scy_fp) >> 16) as usize).min(src_ch - 1);
            let u_row_off = sy * ur + cl_c * up;
            let v_row_off = sy * vr + cl_c * vp;
            let mut sx_acc: u64 = 0;
            for cx in 0..dst_cw {
                let sx = ((sx_acc >> 16) as usize).min(src_cw - 1);
                let ui = u_row_off + sx * up;
                let vi = v_row_off + sx * vp;
                let di = cy * enc_c_stride + cx;
                if di < du.len() && di < dv.len() {
                    du[di] = if ui < u_slice.len() { u_slice[ui] } else { 128 };
                    dv[di] = if vi < v_slice.len() { v_slice[vi] } else { 128 };
                }
                sx_acc += scx_fp;
            }
        }
    }

    true
}

pub fn build_720p_hw_proxy(
    src_dup_fd: i32,
    file_size: i64,
    out_path: PathBuf,
    proxy_gen: Arc<AtomicU64>,
    my_gen: u64,
    progress_pct: Arc<AtomicU8>,
) -> Result<PathBuf, String> {
    let is_cancelled = || proxy_gen.load(Ordering::Relaxed) != my_gen;

    let t0 = read_ticks();
    let _ = ve_hal::cpu::unpin_current_thread_all_cores();
    let api = media_api().map_err(|e| format!("media_api: {e}"))?;

    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let extractor = unsafe { (api.extractor_new)() };
    if extractor.is_null() {
        return Err("proxy extractor_new null".to_string());
    }
    let st = unsafe { (api.extractor_set_data_source_fd)(extractor, src_dup_fd, 0, file_size) };
    if st != 0 {
        unsafe { (api.extractor_delete)(extractor) };
        return Err(format!("proxy setDataSourceFd err={st}"));
    }

    let track_count = unsafe { (api.extractor_get_track_count)(extractor) };
    let mut track_idx: Option<usize> = None;
    let mut track_fmt: *mut c_void = core::ptr::null_mut();
    let mut mime = String::new();
    for i in 0..track_count {
        let fmt = unsafe { (api.extractor_get_track_format)(extractor, i) };
        if fmt.is_null() {
            continue;
        }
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
        return Err("proxy: no video track".to_string());
    };

    let mut src_w = 1920i32;
    let mut src_h = 1080i32;
    let mut rot_deg = 0i32;
    let mut dur_us = 10_000_000i64;
    unsafe {
        let _ = (api.format_get_int32)(track_fmt, c"width".as_ptr(), &mut src_w);
        let _ = (api.format_get_int32)(track_fmt, c"height".as_ptr(), &mut src_h);
        let _ = (api.format_get_int32)(track_fmt, c"rotation-degrees".as_ptr(), &mut rot_deg);
        let _ = (api.format_get_int64)(track_fmt, c"durationUs".as_ptr(), &mut dur_us);
        let _ = (api.extractor_select_track)(extractor, tidx);
        (api.format_set_int32)(track_fmt, c"operating-rate".as_ptr(), 1000);
        (api.format_set_int32)(track_fmt, c"priority".as_ptr(), 0);
    }

    let (dst_w, dst_h) = compute_turbo_proxy_dims(src_w.max(64) as u32, src_h.max(64) as u32);
    klog::log(
        KLevel::Info,
        "PROXY",
        &format!(
            "Turbo 540p Proxy START: {}x{} -> {}x{} (30fps, GOP=1s, AImageReader YUV420)",
            src_w, src_h, dst_w, dst_h
        ),
    );

    let mut reader: *mut c_void = core::ptr::null_mut();
    let r_st = unsafe {
        (api.image_reader_new_with_usage)(
            src_w.max(64),
            src_h.max(64),
            AIMAGE_FORMAT_YUV_420_888,
            AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
            PROXY_READER_SLOTS,
            &mut reader,
        )
    };
    if r_st != 0 || reader.is_null() {
        unsafe {
            (api.format_delete)(track_fmt);
            (api.extractor_delete)(extractor);
        }
        return Err(format!("proxy AImageReader err={r_st}"));
    }
    let mut reader_win: *mut c_void = core::ptr::null_mut();
    if unsafe { (api.image_reader_get_window)(reader, &mut reader_win) } != 0 || reader_win.is_null() {
        unsafe {
            (api.image_reader_delete)(reader);
            (api.format_delete)(track_fmt);
            (api.extractor_delete)(extractor);
        }
        return Err("proxy AImageReader_getWindow failed".to_string());
    }

    let mut dec: *mut c_void = core::ptr::null_mut();
    let mut dec_candidates: Vec<Option<&str>> = vec![None];
    for &n in sw_decoder_names(&mime) {
        dec_candidates.push(Some(n));
    }
    for cand in dec_candidates {
        let c = match cand {
            Some(name) => {
                if let (Some(create_fn), Ok(cn)) = (api.codec_create_by_name, CString::new(name)) {
                    unsafe { create_fn(cn.as_ptr()) }
                } else {
                    core::ptr::null_mut()
                }
            }
            None => {
                if let Ok(cm) = CString::new(mime.as_str()) {
                    unsafe { (api.codec_create_decoder_by_type)(cm.as_ptr()) }
                } else {
                    core::ptr::null_mut()
                }
            }
        };
        if c.is_null() {
            continue;
        }
        if unsafe { (api.codec_configure)(c, track_fmt, reader_win, core::ptr::null_mut(), 0) } == 0
            && unsafe { (api.codec_start)(c) } == 0
        {
            dec = c;
            break;
        }
        unsafe { (api.codec_delete)(c) };
    }
    unsafe { (api.format_delete)(track_fmt) };
    if dec.is_null() {
        unsafe {
            (api.image_reader_delete)(reader);
            (api.extractor_delete)(extractor);
        }
        return Err("proxy: failed to open surface decoder".to_string());
    }

    let mut enc: *mut c_void = core::ptr::null_mut();
    let mut enc_is_nv12 = true;
    for &(cf, is_nv12) in &[
        (COLOR_FORMAT_YUV420_SEMIPLANAR, true),
        (COLOR_FORMAT_YUV420_PLANAR, false),
    ] {
        let e = unsafe { (api.codec_create_encoder_by_type)(c"video/avc".as_ptr()) };
        if e.is_null() {
            continue;
        }
        let efmt = unsafe { (api.format_new)() };
        unsafe {
            (api.format_set_string)(efmt, c"mime".as_ptr(), c"video/avc".as_ptr());
            (api.format_set_int32)(efmt, c"width".as_ptr(), dst_w as i32);
            (api.format_set_int32)(efmt, c"height".as_ptr(), dst_h as i32);
            (api.format_set_int32)(efmt, c"color-format".as_ptr(), cf);
            (api.format_set_int32)(efmt, c"bitrate".as_ptr(), 3_800_000);
            (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), 30);
            (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
            (api.format_set_int32)(efmt, c"operating-rate".as_ptr(), 1000);
            (api.format_set_int32)(efmt, c"priority".as_ptr(), 0);
        }
        let ok = unsafe {
            (api.codec_configure)(
                e,
                efmt,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                AMEDIACODEC_CONFIGURE_FLAG_ENCODE,
            )
        } == 0
            && unsafe { (api.codec_start)(e) } == 0;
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
            let _ = (api.codec_stop)(dec);
            let _ = (api.codec_delete)(dec);
            (api.image_reader_delete)(reader);
            let _ = (api.extractor_delete)(extractor);
        }
        return Err("proxy: failed to open HW H.264 encoder".to_string());
    }

    let mut enc_stride = dst_w as usize;
    let mut enc_slice_h = dst_h as usize;
    if let Some(get_in_fmt) = api.codec_get_input_format {
        let inf = unsafe { get_in_fmt(enc) };
        if !inf.is_null() {
            let mut s = 0i32;
            let mut sh = 0i32;
            unsafe {
                if (api.format_get_int32)(inf, c"stride".as_ptr(), &mut s) && s >= dst_w as i32 {
                    enc_stride = s as usize;
                }
                if (api.format_get_int32)(inf, c"slice-height".as_ptr(), &mut sh) && sh >= dst_h as i32 {
                    enc_slice_h = sh as usize;
                }
                let _ = (api.format_delete)(inf);
            }
        }
    }

    let cpath = CString::new(out_path.to_string_lossy().as_bytes()).map_err(|_| "bad out_path")?;
    let out_fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
            0o600,
        )
    };
    if out_fd < 0 {
        unsafe {
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            let _ = (api.codec_stop)(dec);
            let _ = (api.codec_delete)(dec);
            (api.image_reader_delete)(reader);
            let _ = (api.extractor_delete)(extractor);
        }
        return Err("proxy: open output mp4 failed".to_string());
    }
    let muxer = unsafe { (api.muxer_new)(out_fd, 0) };
    if muxer.is_null() {
        unsafe {
            libc::close(out_fd);
            let _ = (api.codec_stop)(enc);
            let _ = (api.codec_delete)(enc);
            let _ = (api.codec_stop)(dec);
            let _ = (api.codec_delete)(dec);
            (api.image_reader_delete)(reader);
            let _ = (api.extractor_delete)(extractor);
        }
        return Err("proxy: AMediaMuxer_new failed".to_string());
    }
    if rot_deg != 0 {
        if let Some(set_ori) = api.muxer_set_orientation_hint {
            unsafe {
                let _ = set_ori(muxer, rot_deg);
            }
        }
    }

    let (tx, rx) = mpsc::sync_channel::<ProxyAImage>(2);
    let enc_addr = enc as usize;
    let mux_addr = muxer as usize;
    let pgen_enc = Arc::clone(&proxy_gen);
    let pct_enc = Arc::clone(&progress_pct);
    progress_pct.store(1, Ordering::Relaxed);

    let enc_thread = std::thread::spawn(move || -> (bool, u64) {
        let _ = ve_hal::cpu::unpin_current_thread_all_cores();
        let enc_ptr = enc_addr as *mut c_void;
        let mux_ptr = mux_addr as *mut c_void;
        let mut mux_started = false;
        let mut mux_track: usize = 0;
        let mut enc_frames: u64 = 0;
        let mut last_log_pct: u8 = 0;
        let mut log_once = false;
        let mut e_info = AMediaCodecBufferInfo::default();
        let frame_bytes = (enc_stride * enc_slice_h * 3) / 2;

        let drain_enc = |mux_started: &mut bool,
                         mux_track: &mut usize,
                         e_info: &mut AMediaCodecBufferInfo,
                         timeout_us: i64|
         -> bool {
            loop {
                let eout = unsafe { (api.codec_dequeue_output_buffer)(enc_ptr, e_info, timeout_us) };
                if eout == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                    let of = unsafe { (api.codec_get_output_format)(enc_ptr) };
                    if !of.is_null() && !*mux_started {
                        let tid = unsafe { (api.muxer_add_track)(mux_ptr, of) };
                        unsafe {
                            let _ = (api.format_delete)(of);
                        }
                        if tid >= 0 && unsafe { (api.muxer_start)(mux_ptr) } == 0 {
                            *mux_track = tid as usize;
                            *mux_started = true;
                        }
                    }
                } else if eout >= 0 {
                    let is_cfg = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;
                    let is_eos = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                    if *mux_started && !is_cfg && e_info.size > 0 {
                        let mut cap = 0usize;
                        let ptr = unsafe { (api.codec_get_output_buffer)(enc_ptr, eout as usize, &mut cap) };
                        if !ptr.is_null() {
                            unsafe {
                                let _ = (api.muxer_write_sample_data)(mux_ptr, *mux_track, ptr, e_info);
                            }
                        }
                    }
                    unsafe {
                        let _ = (api.codec_release_output_buffer)(enc_ptr, eout as usize, false);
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

        while let Ok(frame) = rx.recv() {
            if pgen_enc.load(Ordering::Relaxed) != my_gen {
                break;
            }
            let ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 25_000) };
            if ein >= 0 {
                let mut dst_cap = 0usize;
                let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc_ptr, ein as usize, &mut dst_cap) };
                if !dst_ptr.is_null() && dst_cap >= frame_bytes {
                    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst_cap) };
                    if downscale_aimage_to_encoder(
                        api,
                        frame.img,
                        dst_slice,
                        dst_w as usize,
                        dst_h as usize,
                        enc_stride,
                        enc_slice_h,
                        enc_is_nv12,
                        &mut log_once,
                    ) {
                        unsafe {
                            let _ = (api.codec_queue_input_buffer)(
                                enc_ptr,
                                ein as usize,
                                0,
                                frame_bytes,
                                frame.pts_us.max(0) as u64,
                                0,
                            );
                        }
                        enc_frames += 1;
                        if dur_us > 0 {
                            let pct = ((frame.pts_us.max(0) * 100) / dur_us).clamp(1, 99) as u8;
                            pct_enc.store(pct, Ordering::Relaxed);
                            if pct >= last_log_pct + 25 {
                                last_log_pct = pct;
                                klog::log(
                                    KLevel::Info,
                                    "PROXY",
                                    &format!("Turbo 540p Proxy {pct}% ({enc_frames}f)"),
                                );
                            }
                        }
                    } else {
                        unsafe {
                            let _ = (api.codec_queue_input_buffer)(
                                enc_ptr,
                                ein as usize,
                                0,
                                0,
                                frame.pts_us.max(0) as u64,
                                0,
                            );
                        }
                    }
                }
            }
            drop(frame);
            let _ = drain_enc(&mut mux_started, &mut mux_track, &mut e_info, 0);
        }

        if pgen_enc.load(Ordering::Relaxed) == my_gen {
            for _ in 0..20 {
                let ein = unsafe { (api.codec_dequeue_input_buffer)(enc_ptr, 10_000) };
                if ein >= 0 {
                    unsafe {
                        let _ = (api.codec_queue_input_buffer)(
                            enc_ptr,
                            ein as usize,
                            0,
                            0,
                            0,
                            AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        );
                    }
                    break;
                }
                let _ = drain_enc(&mut mux_started, &mut mux_track, &mut e_info, 1_000);
            }
            for _ in 0..120 {
                if drain_enc(&mut mux_started, &mut mux_track, &mut e_info, 4_000) {
                    break;
                }
            }
        }
        (mux_started, enc_frames)
    });

    let mut dec_in_eos = false;
    let mut dec_out_eos = false;
    let mut last_kept_pts: i64 = -100_000;
    let mut kept_count: u64 = 0;
    let mut d_info = AMediaCodecBufferInfo::default();

    while !dec_out_eos && !is_cancelled() {
        for _ in 0..6 {
            if dec_in_eos {
                break;
            }
            let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 0) };
            if in_idx < 0 {
                break;
            }
            let mut cap = 0usize;
            let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 {
                break;
            }
            let sz = unsafe { (api.extractor_read_sample_data)(extractor, ptr, cap) };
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
            let pts = unsafe { (api.extractor_get_sample_time)(extractor) }.max(0) as u64;
            unsafe {
                let _ = (api.codec_queue_input_buffer)(dec, in_idx as usize, 0, sz as usize, pts, 0);
                let _ = (api.extractor_advance)(extractor);
            }
        }

        let out_idx = unsafe { (api.codec_dequeue_output_buffer)(dec, &mut d_info, 4_000) };
        if out_idx >= 0 {
            let is_eos = (d_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
            let pts = d_info.presentation_time_us;
            let keep = d_info.size > 0 && (pts - last_kept_pts >= 31_000 || kept_count == 0);

            unsafe {
                let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, keep);
            }

            if keep {
                last_kept_pts = pts;
                kept_count += 1;
                let mut acquired: *mut c_void = core::ptr::null_mut();
                for _ in 0..25 {
                    let ast = unsafe { (api.image_reader_acquire_next_image)(reader, &mut acquired) };
                    if ast == 0 && !acquired.is_null() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                if !acquired.is_null() {
                    let frame = ProxyAImage {
                        api,
                        img: acquired,
                        pts_us: pts,
                    };
                    if tx.send(frame).is_err() {
                        break;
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

    drop(tx);
    let (mux_started, enc_frames) = enc_thread.join().unwrap_or((false, 0));

    unsafe {
        if mux_started {
            let _ = (api.muxer_stop)(muxer);
        }
        let _ = (api.muxer_delete)(muxer);
        libc::close(out_fd);
        let _ = (api.codec_stop)(enc);
        let _ = (api.codec_delete)(enc);
        let _ = (api.codec_stop)(dec);
        let _ = (api.codec_delete)(dec);
        (api.image_reader_delete)(reader);
        let _ = (api.extractor_delete)(extractor);
    }

    if is_cancelled() || !mux_started || enc_frames < 2 {
        let _ = std::fs::remove_file(&out_path);
        progress_pct.store(255, Ordering::Relaxed);
        return Err("proxy cancelled or empty".to_string());
    }

    let sec = ticks_to_ns(read_ticks().saturating_sub(t0)) as f64 / 1e9;
    let sz_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    progress_pct.store(255, Ordering::Relaxed);
    klog::log(
        KLevel::Info,
        "PROXY",
        &format!(
            "DONE Turbo 540p HW Proxy: {enc_frames}f ({sz_mb:.1}MB) in {sec:.2}s ({:.1} fps transcode)",
            enc_frames as f64 / sec.max(0.01)
        ),
    );
    Ok(out_path)
}
