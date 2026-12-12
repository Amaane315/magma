use crate::ndk_media::{
    AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_CONFIGURE_FLAG_ENCODE, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMediaCodecBufferInfo, COLOR_FORMAT_YUV420_FLEXIBLE,
    COLOR_FORMAT_YUV420_PLANAR, COLOR_FORMAT_YUV420_SEMIPLANAR, media_api,
};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

fn round_down_16(v: u32) -> u32 {
    (v & !15).max(16)
}

fn compute_proxy_dims(src_w: u32, src_h: u32) -> (u32, u32) {
    let long = src_w.max(src_h) as f32;
    let short = src_w.min(src_h) as f32;
    let scale = (1280.0 / long).min(720.0 / short).min(1.0);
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

#[allow(clippy::too_many_arguments)]
fn downscale_yuv_parallel(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    src_slice_h: usize,
    src_fmt: i32,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    dst_stride: usize,
    dst_slice_h: usize,
    dst_is_nv12: bool,
) {
    let src_y_len = src_stride * src_slice_h;
    if src.len() < src_y_len {
        return;
    }
    let dst_y_len = dst_stride * dst_slice_h;
    if dst.len() < dst_y_len + (dst_stride * (dst_h / 2)) {
        return;
    }

    let (dst_y_buf, dst_uv_buf) = dst.split_at_mut(dst_y_len);
    let src_y = &src[..src_y_len];
    let src_uv = &src[src_y_len..];
    let src_is_planar = src_fmt == COLOR_FORMAT_YUV420_PLANAR;

    let stripes = 4usize.min(dst_h.max(1));
    let rows_per_stripe = dst_h.div_ceil(stripes);
    let sx_fp = ((src_w as u64) << 16) / (dst_w.max(1) as u64);
    let sy_fp = ((src_h as u64) << 16) / (dst_h.max(1) as u64);

    std::thread::scope(|s| {
        let mut y_rem = &mut dst_y_buf[..dst_stride * dst_h];
        for band in 0..stripes {
            let y0 = band * rows_per_stripe;
            if y0 >= dst_h {
                break;
            }
            let y1 = (y0 + rows_per_stripe).min(dst_h);
            let take_bytes = (y1 - y0) * dst_stride;
            let (chunk, rest) = y_rem.split_at_mut(take_bytes);
            y_rem = rest;

            s.spawn(move || {
                for dy_local in 0..(y1 - y0) {
                    let dy = y0 + dy_local;
                    let sy0 = ((dy as u64 * sy_fp) >> 16) as usize;
                    let sy1 = (sy0 + 1).min(src_h - 1);
                    let row0 = &src_y[sy0 * src_stride..];
                    let row1 = &src_y[sy1 * src_stride..];
                    let out_row = &mut chunk[dy_local * dst_stride..dy_local * dst_stride + dst_w];

                    for (dx, out_px) in out_row.iter_mut().enumerate() {
                        let sx0 = ((dx as u64 * sx_fp) >> 16) as usize;
                        let sx1 = (sx0 + 1).min(src_w - 1);
                        let sum = row0[sx0] as u32
                            + row0[sx1] as u32
                            + row1[sx0] as u32
                            + row1[sx1] as u32;
                        *out_px = ((sum + 2) >> 2) as u8;
                    }
                }
            });
        }
    });

    let src_cw = (src_w / 2).max(1);
    let src_ch = (src_h / 2).max(1);
    let dst_cw = (dst_w / 2).max(1);
    let dst_ch = (dst_h / 2).max(1);
    let src_c_stride = (src_stride / 2).max(1);
    let src_c_slice = (src_slice_h / 2).max(1);
    let dst_c_stride = (dst_stride / 2).max(1);
    let dst_c_slice = (dst_slice_h / 2).max(1);

    let scx_fp = ((src_cw as u64) << 16) / (dst_cw as u64);
    let scy_fp = ((src_ch as u64) << 16) / (dst_ch as u64);

    if dst_is_nv12 {
        for cy in 0..dst_ch {
            let sy = (((cy as u64 * scy_fp) >> 16) as usize).min(src_ch - 1);
            let out_off = cy * dst_stride;
            if out_off + dst_w > dst_uv_buf.len() {
                break;
            }
            for cx in 0..dst_cw {
                let sx = (((cx as u64 * scx_fp) >> 16) as usize).min(src_cw - 1);
                let (u, v) = if src_is_planar {
                    let u_off = sy * src_c_stride + sx;
                    let v_off = src_c_stride * src_c_slice + sy * src_c_stride + sx;
                    if v_off < src_uv.len() {
                        (src_uv[u_off], src_uv[v_off])
                    } else {
                        (128, 128)
                    }
                } else {
                    let uv_off = sy * src_stride + sx * 2;
                    if uv_off + 1 < src_uv.len() {
                        (src_uv[uv_off], src_uv[uv_off + 1])
                    } else {
                        (128, 128)
                    }
                };
                dst_uv_buf[out_off + cx * 2] = u;
                dst_uv_buf[out_off + cx * 2 + 1] = v;
            }
        }
    } else {
        let dst_u_len = dst_c_stride * dst_c_slice;
        if dst_uv_buf.len() < dst_u_len * 2 {
            return;
        }
        let (du, dv) = dst_uv_buf.split_at_mut(dst_u_len);
        for cy in 0..dst_ch {
            let sy = (((cy as u64 * scy_fp) >> 16) as usize).min(src_ch - 1);
            for cx in 0..dst_cw {
                let sx = (((cx as u64 * scx_fp) >> 16) as usize).min(src_cw - 1);
                let (u, v) = if src_is_planar {
                    let u_off = sy * src_c_stride + sx;
                    let v_off = src_c_stride * src_c_slice + sy * src_c_stride + sx;
                    if v_off < src_uv.len() {
                        (src_uv[u_off], src_uv[v_off])
                    } else {
                        (128, 128)
                    }
                } else {
                    let uv_off = sy * src_stride + sx * 2;
                    if uv_off + 1 < src_uv.len() {
                        (src_uv[uv_off], src_uv[uv_off + 1])
                    } else {
                        (128, 128)
                    }
                };
                let dst_i = cy * dst_c_stride + cx;
                if dst_i < du.len() && dst_i < dv.len() {
                    du[dst_i] = u;
                    dv[dst_i] = v;
                }
            }
        }
    }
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
        (api.format_set_int32)(track_fmt, c"color-format".as_ptr(), COLOR_FORMAT_YUV420_FLEXIBLE);
    }
    let (dst_w, dst_h) = compute_proxy_dims(src_w.max(64) as u32, src_h.max(64) as u32);
    klog::log(
        KLevel::Info,
        "PROXY",
        &format!(
            "Start 8-Core+HW 720p Proxy: {}x{} -> {}x{} (30fps, GOP=1s, rot={})",
            src_w, src_h, dst_w, dst_h, rot_deg
        ),
    );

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
        if unsafe { (api.codec_configure)(c, track_fmt, core::ptr::null_mut(), core::ptr::null_mut(), 0) } == 0
            && unsafe { (api.codec_start)(c) } == 0
        {
            dec = c;
            break;
        }
        unsafe { (api.codec_delete)(c) };
    }
    unsafe { (api.format_delete)(track_fmt) };
    if dec.is_null() {
        unsafe { (api.extractor_delete)(extractor) };
        return Err("proxy: failed to open byte-buffer decoder".to_string());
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
            (api.format_set_int32)(efmt, c"bitrate".as_ptr(), 5_000_000);
            (api.format_set_int32)(efmt, c"frame-rate".as_ptr(), 30);
            (api.format_set_int32)(efmt, c"i-frame-interval".as_ptr(), 1);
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

    let mut dec_stride = src_w.max(64) as usize;
    let mut dec_slice_h = src_h.max(64) as usize;
    let mut dec_cf = COLOR_FORMAT_YUV420_PLANAR;
    let mut dec_in_eos = false;
    let mut dec_out_eos = false;
    let mut enc_in_eos = false;
    let mut enc_out_eos = false;
    let mut mux_started = false;
    let mut mux_track: usize = 0;
    let mut last_enc_pts: i64 = -100_000;
    let mut enc_frames: u64 = 0;
    let mut last_log_pct: u8 = 0;
    let mut eos_drain_polls: u32 = 0;
    progress_pct.store(1, Ordering::Relaxed);

    let mut d_info = AMediaCodecBufferInfo::default();
    let mut e_info = AMediaCodecBufferInfo::default();

    while !enc_out_eos && !is_cancelled() {
        if !dec_in_eos {
            let in_idx = unsafe { (api.codec_dequeue_input_buffer)(dec, 2_000) };
            if in_idx >= 0 {
                let mut cap = 0usize;
                let ptr = unsafe { (api.codec_get_input_buffer)(dec, in_idx as usize, &mut cap) };
                if !ptr.is_null() && cap > 0 {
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
                    } else {
                        let pts = unsafe { (api.extractor_get_sample_time)(extractor) }.max(0) as u64;
                        unsafe {
                            let _ = (api.codec_queue_input_buffer)(dec, in_idx as usize, 0, sz as usize, pts, 0);
                            let _ = (api.extractor_advance)(extractor);
                        }
                    }
                }
            }
        }

        if !dec_out_eos {
            let out_idx = unsafe { (api.codec_dequeue_output_buffer)(dec, &mut d_info, 3_000) };
            if out_idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                let of = unsafe { (api.codec_get_output_format)(dec) };
                if !of.is_null() {
                    let mut s = 0i32;
                    let mut sh = 0i32;
                    let mut cf = 0i32;
                    unsafe {
                        if (api.format_get_int32)(of, c"stride".as_ptr(), &mut s) && s >= src_w {
                            dec_stride = s as usize;
                        }
                        if (api.format_get_int32)(of, c"slice-height".as_ptr(), &mut sh) && sh >= src_h {
                            dec_slice_h = sh as usize;
                        }
                        if (api.format_get_int32)(of, c"color-format".as_ptr(), &mut cf) {
                            dec_cf = cf;
                        }
                        let _ = (api.format_delete)(of);
                    }
                }
            } else if out_idx >= 0 {
                let is_eos = (d_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                let pts = d_info.presentation_time_us;
                let keep = d_info.size > 0 && (pts - last_enc_pts >= 31_000 || enc_frames == 0);
                if keep {
                    let mut src_cap = 0usize;
                    let src_ptr = unsafe { (api.codec_get_output_buffer)(dec, out_idx as usize, &mut src_cap) };
                    let ein = unsafe { (api.codec_dequeue_input_buffer)(enc, 15_000) };
                    if ein >= 0 && !src_ptr.is_null() && src_cap > 0 {
                        let mut dst_cap = 0usize;
                        let dst_ptr = unsafe { (api.codec_get_input_buffer)(enc, ein as usize, &mut dst_cap) };
                        let frame_bytes = (enc_stride * enc_slice_h * 3) / 2;
                        if !dst_ptr.is_null() && dst_cap >= frame_bytes {
                            let src_slice = unsafe {
                                core::slice::from_raw_parts(
                                    src_ptr.add(d_info.offset.max(0) as usize),
                                    (d_info.size as usize)
                                        .min(src_cap.saturating_sub(d_info.offset.max(0) as usize)),
                                )
                            };
                            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst_cap) };
                            downscale_yuv_parallel(
                                src_slice,
                                src_w as usize,
                                src_h as usize,
                                dec_stride,
                                dec_slice_h,
                                dec_cf,
                                dst_slice,
                                dst_w as usize,
                                dst_h as usize,
                                enc_stride,
                                enc_slice_h,
                                enc_is_nv12,
                            );
                            unsafe {
                                let _ = (api.codec_queue_input_buffer)(
                                    enc,
                                    ein as usize,
                                    0,
                                    frame_bytes,
                                    pts.max(0) as u64,
                                    0,
                                );
                            }
                            last_enc_pts = pts;
                            enc_frames += 1;
                            if dur_us > 0 {
                                let pct = ((pts.max(0) * 100) / dur_us).clamp(1, 99) as u8;
                                progress_pct.store(pct, Ordering::Relaxed);
                                if pct >= last_log_pct + 25 {
                                    last_log_pct = pct;
                                    klog::log(
                                        KLevel::Info,
                                        "PROXY",
                                        &format!("720p HW Proxy build {pct}% ({enc_frames} frames)"),
                                    );
                                }
                            }
                        } else {
                            unsafe {
                                let _ = (api.codec_queue_input_buffer)(
                                    enc,
                                    ein as usize,
                                    0,
                                    0,
                                    pts.max(0) as u64,
                                    0,
                                );
                            }
                        }
                    }
                }
                unsafe {
                    let _ = (api.codec_release_output_buffer)(dec, out_idx as usize, false);
                }
                if is_eos {
                    dec_out_eos = true;
                }
            }
        }

        if dec_out_eos && !enc_in_eos {
            let ein = unsafe { (api.codec_dequeue_input_buffer)(enc, 10_000) };
            if ein >= 0 {
                enc_in_eos = true;
                unsafe {
                    let _ = (api.codec_queue_input_buffer)(
                        enc,
                        ein as usize,
                        0,
                        0,
                        0,
                        AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                    );
                }
            }
        }

        loop {
            let eout = unsafe { (api.codec_dequeue_output_buffer)(enc, &mut e_info, 1_500) };
            if eout == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
                let of = unsafe { (api.codec_get_output_format)(enc) };
                if !of.is_null() && !mux_started {
                    let tid = unsafe { (api.muxer_add_track)(muxer, of) };
                    unsafe {
                        let _ = (api.format_delete)(of);
                    }
                    if tid >= 0 && unsafe { (api.muxer_start)(muxer) } == 0 {
                        mux_track = tid as usize;
                        mux_started = true;
                    }
                }
            } else if eout >= 0 {
                eos_drain_polls = 0;
                let is_cfg = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;
                let is_eos = (e_info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if mux_started && !is_cfg && e_info.size > 0 {
                    let mut cap = 0usize;
                    let ptr = unsafe { (api.codec_get_output_buffer)(enc, eout as usize, &mut cap) };
                    if !ptr.is_null() {
                        unsafe {
                            let _ = (api.muxer_write_sample_data)(muxer, mux_track, ptr, &e_info);
                        }
                    }
                }
                unsafe {
                    let _ = (api.codec_release_output_buffer)(enc, eout as usize, false);
                }
                if is_eos {
                    enc_out_eos = true;
                    break;
                }
            } else if eout == AMEDIACODEC_INFO_TRY_AGAIN_LATER {
                if enc_in_eos {
                    eos_drain_polls += 1;
                    if eos_drain_polls >= 150 {
                        enc_out_eos = true;
                    }
                }
                break;
            }
        }
    }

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
            "DONE 720p HW Proxy: {enc_frames}f ({sz_mb:.1}MB) in {sec:.2}s ({:.1} fps transcode)",
            enc_frames as f64 / sec.max(0.01)
        ),
    );
    Ok(out_path)
}
