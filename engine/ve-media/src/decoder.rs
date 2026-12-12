use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AHardwareBufferDesc, AIMAGE_FORMAT_PRIVATE,
    AIMAGE_FORMAT_YUV_420_888, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    MediaNdkApi, media_api,
};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const MAX_READER_IMAGES: i32 = 6;

pub struct DecodedVideoFrame {
    image: *mut c_void,
    ahb: *mut c_void,
    pub video_gen: u64,
    pub pts_us: i64,
    pub width: u32,
    pub height: u32,
    pub ahb_width: u32,
    pub ahb_height: u32,
    pub rotation_deg: i32,
}

unsafe impl Send for DecodedVideoFrame {}
unsafe impl Sync for DecodedVideoFrame {}

impl DecodedVideoFrame {
    #[inline]
    pub fn ahb_ptr(&self) -> *mut c_void {
        self.ahb
    }

    #[inline]
    pub fn ahb_key(&self) -> usize {
        self.ahb as usize
    }
}

impl Drop for DecodedVideoFrame {
    fn drop(&mut self) {
        if !self.image.is_null() {
            if let Ok(api) = media_api() {
                unsafe { (api.image_delete)(self.image) };
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct VpuStats {
    pub active: bool,
    pub video_gen: u64,
    pub width: u32,
    pub height: u32,
    pub rotation_deg: i32,
    pub duration_sec: f32,
    pub decoded_frames: u64,
    pub seeks: u64,
    pub last_decode_us: u64,
    pub last_seek_ms: f32,
}

struct PendingLoad {
    dup_fd: i32,
    file_size: i64,
    name: String,
    video_gen: u64,
}

struct SharedPlayer {
    pending_load: Mutex<Option<PendingLoad>>,
    pending_unload: AtomicBool,
    latest_frame: Mutex<Option<Arc<DecodedVideoFrame>>>,
    stats: Mutex<VpuStats>,
    source_time_bits: AtomicU32,
    playing: AtomicBool,
    stop: AtomicBool,
    gen_counter: AtomicU64,
    dirty_wake: Arc<AtomicBool>,
}

struct ActivePipeline {
    api: &'static MediaNdkApi,
    dup_fd: i32,
    extractor: *mut c_void,
    codec: *mut c_void,
    reader: *mut c_void,
    video_gen: u64,
    width: u32,
    height: u32,
    rotation_deg: i32,
    duration_us: i64,
    last_pts_us: i64,
    eos_in: bool,
    is_sw_fallback: bool,
}

fn software_codec_candidates(mime: &str) -> &'static [&'static str] {
    match mime {
        "video/avc" => &["c2.android.avc.decoder", "OMX.google.h264.decoder"],
        "video/hevc" => &["c2.android.hevc.decoder", "OMX.google.hevc.decoder"],
        "video/x-vnd.on2.vp9" => &["c2.android.vp9.decoder", "OMX.google.vp9.decoder"],
        "video/x-vnd.on2.vp8" => &["c2.android.vp8.decoder", "OMX.google.vp8.decoder"],
        "video/av01" => &["c2.android.av1.decoder", "c2.android.dav1d.decoder"],
        "video/mp4v-es" => &["c2.android.mpeg4.decoder", "OMX.google.mpeg4.decoder"],
        _ => &[],
    }
}

fn try_open_codec_and_reader(
    api: &'static MediaNdkApi,
    fmt: *mut c_void,
    mime: &str,
    width: i32,
    height: i32,
    explicit_codec_name: Option<&str>,
    img_format: i32,
) -> Result<(*mut c_void, *mut c_void), String> {
    let mut reader: *mut c_void = core::ptr::null_mut();
    let r_st = unsafe {
        (api.image_reader_new_with_usage)(
            width,
            height,
            img_format,
            AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
            MAX_READER_IMAGES,
            &mut reader,
        )
    };
    if r_st != 0 || reader.is_null() {
        return Err(format!("AImageReader(fmt=0x{img_format:x}) err={r_st}"));
    }

    let mut surface_win: *mut c_void = core::ptr::null_mut();
    let w_st = unsafe { (api.image_reader_get_window)(reader, &mut surface_win) };
    if w_st != 0 || surface_win.is_null() {
        unsafe { (api.image_reader_delete)(reader) };
        return Err(format!("AImageReader_getWindow err={w_st}"));
    }

    let codec = match explicit_codec_name {
        Some(name) => {
            let Some(create_by_name) = api.codec_create_by_name else {
                unsafe { (api.image_reader_delete)(reader) };
                return Err("AMediaCodec_createCodecByName unavailable".to_string());
            };
            let cname = CString::new(name).map_err(|_| "bad codec name".to_string())?;
            unsafe { create_by_name(cname.as_ptr()) }
        }
        None => {
            let cmime = CString::new(mime).map_err(|_| "bad mime".to_string())?;
            unsafe { (api.codec_create_decoder_by_type)(cmime.as_ptr()) }
        }
    };

    if codec.is_null() {
        unsafe { (api.image_reader_delete)(reader) };
        return Err(format!(
            "create_codec({}) returned NULL",
            explicit_codec_name.unwrap_or(mime)
        ));
    }

    let c_st = unsafe { (api.codec_configure)(codec, fmt, surface_win, core::ptr::null_mut(), 0) };
    if c_st != 0 {
        unsafe {
            (api.codec_delete)(codec);
            (api.image_reader_delete)(reader);
        }
        return Err(format!("configure err={c_st}"));
    }

    let s_st = unsafe { (api.codec_start)(codec) };
    if s_st != 0 {
        unsafe {
            (api.codec_delete)(codec);
            (api.image_reader_delete)(reader);
        }
        return Err(format!("start err={s_st}"));
    }

    Ok((codec, reader))
}

impl ActivePipeline {
    fn open(load: PendingLoad) -> Result<Self, String> {
        let api = media_api().map_err(|e| format!("media_api: {e}"))?;
        let extractor = unsafe { (api.extractor_new)() };
        if extractor.is_null() {
            unsafe { libc::close(load.dup_fd) };
            return Err("AMediaExtractor_new returned NULL".to_string());
        }

        let st = unsafe {
            (api.extractor_set_data_source_fd)(extractor, load.dup_fd, 0, load.file_size)
        };
        if st != 0 {
            unsafe {
                (api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("setDataSourceFd failed ({st})"));
        }

        let track_count = unsafe { (api.extractor_get_track_count)(extractor) };
        let mut chosen_track: Option<usize> = None;
        let mut chosen_fmt: *mut c_void = core::ptr::null_mut();
        let mut chosen_mime = String::new();

        for i in 0..track_count {
            let fmt = unsafe { (api.extractor_get_track_format)(extractor, i) };
            if fmt.is_null() {
                continue;
            }
            let mut mime_ptr: *const c_char = core::ptr::null();
            let has_mime = unsafe { (api.format_get_string)(fmt, c"mime".as_ptr(), &mut mime_ptr) };
            if has_mime && !mime_ptr.is_null() {
                let mime = unsafe { CStr::from_ptr(mime_ptr) }
                    .to_string_lossy()
                    .into_owned();
                if mime.starts_with("video/") {
                    chosen_track = Some(i);
                    chosen_fmt = fmt;
                    chosen_mime = mime;
                    break;
                }
            }
            unsafe { (api.format_delete)(fmt) };
        }

        let Some(track_idx) = chosen_track else {
            unsafe {
                (api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err("No video track found".to_string());
        };

        let mut width: i32 = 1280;
        let mut height: i32 = 720;
        let mut rotation_deg: i32 = 0;
        let mut duration_us: i64 = 10_000_000;
        unsafe {
            let _ = (api.format_get_int32)(chosen_fmt, c"width".as_ptr(), &mut width);
            let _ = (api.format_get_int32)(chosen_fmt, c"height".as_ptr(), &mut height);
            let _ = (api.format_get_int32)(chosen_fmt, c"rotation-degrees".as_ptr(), &mut rotation_deg);
            let _ = (api.format_get_int64)(chosen_fmt, c"durationUs".as_ptr(), &mut duration_us);
            let _ = (api.extractor_select_track)(extractor, track_idx);
        }
        width = width.max(64);
        height = height.max(64);

        klog::log(
            KLevel::Info,
            "VPU",
            &format!(
                "Track #{} '{}' | {} {}x{} rot={} dur={:.2}s",
                track_idx,
                load.name,
                chosen_mime,
                width,
                height,
                rotation_deg,
                duration_us as f64 / 1e6
            ),
        );

        // 4-Tier Automatic Hardware -> Codec2 NEON Fallback Ladder
        let mut opened: Option<(*mut c_void, *mut c_void, String, bool)> = None;
        let mut attempts: Vec<(Option<&str>, i32, &str, bool)> = vec![
            (None, AIMAGE_FORMAT_PRIVATE, "HW_VPU_PRIVATE", false),
            (None, AIMAGE_FORMAT_YUV_420_888, "HW_VPU_YUV420", false),
        ];
        for &sw_name in software_codec_candidates(&chosen_mime) {
            attempts.push((Some(sw_name), AIMAGE_FORMAT_YUV_420_888, sw_name, true));
            attempts.push((Some(sw_name), AIMAGE_FORMAT_PRIVATE, sw_name, true));
        }

        let mut last_err = String::new();
        for (cname, img_fmt, label, is_sw) in attempts {
            match try_open_codec_and_reader(
                api,
                chosen_fmt,
                &chosen_mime,
                width,
                height,
                cname,
                img_fmt,
            ) {
                Ok((codec, reader)) => {
                    let mode_name = format!(
                        "{} (fmt=0x{:x}, {})",
                        label,
                        img_fmt,
                        if is_sw { "SW_NEON_GPU_YCBCR" } else { "HW_SILICON_ZERO_COPY" }
                    );
                    opened = Some((codec, reader, mode_name, is_sw));
                    break;
                }
                Err(e) => {
                    klog::log(
                        KLevel::Warn,
                        "VPU",
                        &format!("Tier {label} (fmt=0x{img_fmt:x}) rejected: {e}"),
                    );
                    last_err = e;
                }
            }
        }

        unsafe { (api.format_delete)(chosen_fmt) };

        let Some((codec, reader, mode_desc, is_sw_fallback)) = opened else {
            unsafe {
                (api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("All HW & SW decoder tiers failed: {last_err}"));
        };

        klog::log(
            KLevel::Info,
            "VPU",
            &format!("ACTIVE DECODER: {mode_desc} | AImageReader x{MAX_READER_IMAGES}"),
        );

        Ok(Self {
            api,
            dup_fd: load.dup_fd,
            extractor,
            codec,
            reader,
            video_gen: load.video_gen,
            width: width as u32,
            height: height as u32,
            rotation_deg,
            duration_us: duration_us.max(100_000),
            last_pts_us: -1_000_000,
            eos_in: false,
            is_sw_fallback,
        })
    }

    fn feed_one_input(&mut self) -> bool {
        if self.eos_in {
            return false;
        }
        let idx = unsafe { (self.api.codec_dequeue_input_buffer)(self.codec, 3_000) };
        if idx < 0 {
            return false;
        }
        let mut cap: usize = 0;
        let ptr = unsafe { (self.api.codec_get_input_buffer)(self.codec, idx as usize, &mut cap) };
        if ptr.is_null() || cap == 0 {
            return false;
        }
        let sample_sz = unsafe { (self.api.extractor_read_sample_data)(self.extractor, ptr, cap) };
        if sample_sz < 0 {
            self.eos_in = true;
            unsafe {
                let _ = (self.api.codec_queue_input_buffer)(
                    self.codec,
                    idx as usize,
                    0,
                    0,
                    0,
                    AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                );
            }
            return false;
        }
        let pts = unsafe { (self.api.extractor_get_sample_time)(self.extractor) }.max(0) as u64;
        unsafe {
            let _ = (self.api.codec_queue_input_buffer)(
                self.codec,
                idx as usize,
                0,
                sample_sz as usize,
                pts,
                0,
            );
            let _ = (self.api.extractor_advance)(self.extractor);
        }
        true
    }

    fn acquire_latest_frame(&self, pts_us: i64) -> Option<Arc<DecodedVideoFrame>> {
        let spins = if self.is_sw_fallback { 24 } else { 14 };
        for _ in 0..spins {
            let mut img: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (self.api.image_reader_acquire_latest_image)(self.reader, &mut img) };
            if st == 0 && !img.is_null() {
                let mut ahb: *mut c_void = core::ptr::null_mut();
                let hst = unsafe { (self.api.image_get_hardware_buffer)(img, &mut ahb) };
                if hst == 0 && !ahb.is_null() {
                    let mut desc = AHardwareBufferDesc::default();
                    unsafe { (self.api.ahb_describe)(ahb, &mut desc) };
                    let ahb_w = if desc.width > 0 { desc.width } else { self.width };
                    let ahb_h = if desc.height > 0 { desc.height } else { self.height };
                    return Some(Arc::new(DecodedVideoFrame {
                        image: img,
                        ahb,
                        video_gen: self.video_gen,
                        pts_us,
                        width: self.width,
                        height: self.height,
                        ahb_width: ahb_w,
                        ahb_height: ahb_h,
                        rotation_deg: self.rotation_deg,
                    }));
                }
                unsafe { (self.api.image_delete)(img) };
            }
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
        None
    }

    fn seek_and_decode(&mut self, target_us: i64) -> (Option<Arc<DecodedVideoFrame>>, f32) {
        let t0 = read_ticks();
        let clamped = target_us.clamp(0, self.duration_us.saturating_sub(16_000));
        unsafe {
            let _ = (self.api.codec_flush)(self.codec);
            let _ = (self.api.extractor_seek_to)(
                self.extractor,
                clamped,
                AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC,
            );
        }
        self.eos_in = false;

        let mut frame_out: Option<Arc<DecodedVideoFrame>> = None;
        let mut info = AMediaCodecBufferInfo::default();
        let deq_timeout = if self.is_sw_fallback { 12_000 } else { 5_000 };

        for _ in 0..120 {
            let _ = self.feed_one_input();
            let out_idx =
                unsafe { (self.api.codec_dequeue_output_buffer)(self.codec, &mut info, deq_timeout) };
            if out_idx >= 0 {
                let pts = info.presentation_time_us;
                let reached = pts + 20_000 >= clamped
                    || (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                unsafe {
                    let _ = (self.api.codec_release_output_buffer)(
                        self.codec,
                        out_idx as usize,
                        reached,
                    );
                }
                if reached {
                    self.last_pts_us = pts;
                    frame_out = self.acquire_latest_frame(pts);
                    break;
                }
            } else if out_idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED
                || out_idx == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED
            {
                continue;
            } else if self.eos_in && out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER {
                break;
            }
        }

        let seek_ms = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e6;
        (frame_out, seek_ms)
    }

    fn step_forward(&mut self, target_us: i64) -> (Option<Arc<DecodedVideoFrame>>, u64) {
        let t0 = read_ticks();
        let clamped = target_us.clamp(0, self.duration_us);
        let mut info = AMediaCodecBufferInfo::default();
        let mut rendered_pts: Option<i64> = None;
        let deq_timeout = if self.is_sw_fallback { 8_000 } else { 2_500 };

        for _ in 0..12 {
            let _ = self.feed_one_input();
            let out_idx =
                unsafe { (self.api.codec_dequeue_output_buffer)(self.codec, &mut info, deq_timeout) };
            if out_idx >= 0 {
                let pts = info.presentation_time_us;
                let is_target = pts + 12_000 >= clamped
                    || (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                unsafe {
                    let _ = (self.api.codec_release_output_buffer)(
                        self.codec,
                        out_idx as usize,
                        is_target,
                    );
                }
                self.last_pts_us = pts;
                if is_target {
                    rendered_pts = Some(pts);
                    break;
                }
            } else if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER {
                break;
            }
        }

        let frame = rendered_pts.and_then(|pts| self.acquire_latest_frame(pts));
        let dec_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
        (frame, dec_us)
    }
}

impl Drop for ActivePipeline {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.codec_stop)(self.codec);
            let _ = (self.api.codec_delete)(self.codec);
            (self.api.image_reader_delete)(self.reader);
            let _ = (self.api.extractor_delete)(self.extractor);
            libc::close(self.dup_fd);
        }
    }
}

pub struct VideoPlayer {
    shared: Arc<SharedPlayer>,
    _worker: JoinHandle<()>,
}

impl VideoPlayer {
    pub fn spawn(little_core_id: usize, dirty_wake: Arc<AtomicBool>) -> Self {
        let shared = Arc::new(SharedPlayer {
            pending_load: Mutex::new(None),
            pending_unload: AtomicBool::new(false),
            latest_frame: Mutex::new(None),
            stats: Mutex::new(VpuStats::default()),
            source_time_bits: AtomicU32::new(0.0f32.to_bits()),
            playing: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            gen_counter: AtomicU64::new(1),
            dirty_wake,
        });

        let sh = Arc::clone(&shared);
        let worker = std::thread::spawn(move || {
            let _ = ve_hal::cpu::pin_current_thread(little_core_id);
            klog::log(
                KLevel::Info,
                "VPU",
                &format!("Zero-Copy VPU worker pinned on LITTLE C{little_core_id}"),
            );

            let mut active: Option<ActivePipeline> = None;

            while !sh.stop.load(Ordering::Relaxed) {
                if sh.pending_unload.swap(false, Ordering::AcqRel) {
                    if let Ok(mut lf) = sh.latest_frame.lock() {
                        *lf = None;
                    }
                    drop(active.take());
                    if let Ok(mut st) = sh.stats.lock() {
                        *st = VpuStats::default();
                    }
                    sh.dirty_wake.store(true, Ordering::Release);
                    klog::log(KLevel::Info, "VPU", "Unloaded active video pipeline");
                }

                let next_load = sh.pending_load.lock().ok().and_then(|mut g| g.take());
                if let Some(load) = next_load {
                    if let Ok(mut lf) = sh.latest_frame.lock() {
                        *lf = None;
                    }
                    drop(active.take());
                    match ActivePipeline::open(load) {
                        Ok(mut pipe) => {
                            let (first_frame, seek_ms) = pipe.seek_and_decode(0);
                            let got_first = first_frame.is_some();
                            if let Some(f) = first_frame {
                                if let Ok(mut lf) = sh.latest_frame.lock() {
                                    *lf = Some(f);
                                }
                                sh.dirty_wake.store(true, Ordering::Release);
                            }
                            klog::log(
                                if got_first { KLevel::Info } else { KLevel::Warn },
                                "VPU",
                                &format!("First frame ready={got_first} in {seek_ms:.1}ms"),
                            );
                            if let Ok(mut st) = sh.stats.lock() {
                                *st = VpuStats {
                                    active: true,
                                    video_gen: pipe.video_gen,
                                    width: pipe.width,
                                    height: pipe.height,
                                    rotation_deg: pipe.rotation_deg,
                                    duration_sec: pipe.duration_us as f32 / 1e6,
                                    decoded_frames: if got_first { 1 } else { 0 },
                                    seeks: 1,
                                    last_decode_us: (seek_ms * 1000.0) as u64,
                                    last_seek_ms: seek_ms,
                                };
                            }
                            active = Some(pipe);
                        }
                        Err(e) => {
                            klog::log(KLevel::Err, "VPU", &format!("Open failed: {e}"));
                        }
                    }
                    continue;
                }

                let Some(pipe) = active.as_mut() else {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    continue;
                };

                let src_sec = f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0);
                let target_us = ((src_sec * 1_000_000.0) as i64).min(pipe.duration_us);
                let delta_us = target_us - pipe.last_pts_us;

                if delta_us < -45_000 || delta_us > 700_000 {
                    let (frame, seek_ms) = pipe.seek_and_decode(target_us);
                    if let Some(f) = frame {
                        if let Ok(mut lf) = sh.latest_frame.lock() {
                            *lf = Some(f);
                        }
                        sh.dirty_wake.store(true, Ordering::Release);
                        if let Ok(mut st) = sh.stats.lock() {
                            st.seeks += 1;
                            st.decoded_frames += 1;
                            st.last_seek_ms = seek_ms;
                        }
                    }
                } else if delta_us >= 14_000 {
                    let (frame, dec_us) = pipe.step_forward(target_us);
                    if let Some(f) = frame {
                        if let Ok(mut lf) = sh.latest_frame.lock() {
                            *lf = Some(f);
                        }
                        sh.dirty_wake.store(true, Ordering::Release);
                        if let Ok(mut st) = sh.stats.lock() {
                            st.decoded_frames += 1;
                            st.last_decode_us = dec_us;
                        }
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(4));
                }
            }
        });

        Self {
            shared,
            _worker: worker,
        }
    }

    pub fn load_fd(&self, raw_fd: i32, name: String) -> Result<u64, String> {
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        if unsafe { libc::fstat(raw_fd, &mut st) } != 0 {
            return Err("fstat failed".to_string());
        }
        let dup_fd = unsafe { libc::dup(raw_fd) };
        if dup_fd < 0 {
            return Err("dup(fd) failed".to_string());
        }
        let video_gen = self.shared.gen_counter.fetch_add(1, Ordering::AcqRel);
        let load = PendingLoad {
            dup_fd,
            file_size: st.st_size as i64,
            name,
            video_gen,
        };
        if let Ok(mut g) = self.shared.pending_load.lock() {
            if let Some(old) = g.replace(load) {
                unsafe { libc::close(old.dup_fd) };
            }
        }
        Ok(video_gen)
    }

    pub fn unload(&self) {
        self.shared.pending_unload.store(true, Ordering::Release);
    }

    #[inline]
    pub fn sync_source_time(&self, source_sec: f32, playing: bool) {
        self.shared
            .source_time_bits
            .store(source_sec.max(0.0).to_bits(), Ordering::Relaxed);
        self.shared.playing.store(playing, Ordering::Relaxed);
    }

    #[inline]
    pub fn latest_frame(&self) -> Option<Arc<DecodedVideoFrame>> {
        self.shared.latest_frame.lock().ok().and_then(|g| g.clone())
    }

    pub fn stats(&self) -> VpuStats {
        self.shared
            .stats
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}
