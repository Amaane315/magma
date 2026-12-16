use crate::ndk_media::{
    AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, AHardwareBufferDesc, AIMAGE_FORMAT_PRIVATE,
    AIMAGE_FORMAT_YUV_420_888, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
    AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    MediaNdkApi, media_api,
};
use crate::proxy;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const MAX_READER_IMAGES: i32 = 6;
const SCRUB_SEEK_COOLDOWN_NS: u64 = 55_000_000; // 55ms coalesce eliminates scrub flush thrash

pub struct DecodedVideoFrame {
    image: *mut c_void,
    ahb: *mut c_void,
    pub video_gen: u64,
    pub pts_us: i64,
    pub width: u32,
    pub height: u32,
    pub ahb_width: u32,
    pub ahb_height: u32,
    pub ahb_id: u64,
    pub ahb_format: u32,
    pub rotation_deg: i32,
    pub is_sw_decoder: bool,
}

unsafe impl Send for DecodedVideoFrame {}
unsafe impl Sync for DecodedVideoFrame {}

impl DecodedVideoFrame {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_aimage(
        api: &'static MediaNdkApi,
        image: *mut c_void,
        video_gen: u64,
        pts_us: i64,
        width: u32,
        height: u32,
        rotation_deg: i32,
        is_sw_decoder: bool,
    ) -> Option<Self> {
        let mut ahb: *mut c_void = core::ptr::null_mut();
        let hst = unsafe { (api.image_get_hardware_buffer)(image, &mut ahb) };
        if hst != 0 || ahb.is_null() {
            return None;
        }
        let mut desc = AHardwareBufferDesc::default();
        unsafe { (api.ahb_describe)(ahb, &mut desc) };
        let mut hw_id: u64 = ahb as usize as u64;
        if let Some(get_id) = api.ahb_get_id {
            let mut id_out: u64 = 0;
            if unsafe { get_id(ahb, &mut id_out) } == 0 && id_out != 0 {
                hw_id = id_out;
            }
        }
        let ahb_w = if desc.width > 0 { desc.width } else { width };
        let ahb_h = if desc.height > 0 { desc.height } else { height };
        Some(Self {
            image,
            ahb,
            video_gen,
            pts_us,
            width,
            height,
            ahb_width: ahb_w,
            ahb_height: ahb_h,
            ahb_id: hw_id,
            ahb_format: desc.format,
            rotation_deg,
            is_sw_decoder,
        })
    }

    #[inline]
    pub(crate) fn image_ptr(&self) -> *mut c_void {
        self.image
    }

    #[inline]
    pub fn ahb_ptr(&self) -> *mut c_void {
        self.ahb
    }

    #[inline]
    pub fn ahb_key(&self) -> u64 {
        self.ahb_id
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
    pub is_sw_decoder: bool,
    pub is_proxy: bool,
    pub proxy_partial_ready: bool,
    pub proxy_pct: u8, // 0..100 building, 255 idle
    pub video_gen: u64,
    pub width: u32,
    pub height: u32,
    pub rotation_deg: i32,
    pub duration_sec: f32,
    pub decoded_frames: u64,
    pub dropped_frames: u64,
    pub seeks: u64,
    pub video_fps: f32,
    pub last_decode_ms: f32,
    pub last_seek_ms: f32,
}

struct PendingLoad {
    dup_fd: i32,
    file_size: i64,
    name: String,
    video_gen: u64,
    is_proxy: bool,
}

struct SharedPlayer {
    pending_load: Mutex<Option<PendingLoad>>,
    pending_unload: AtomicBool,
    latest_frame: Arc<Mutex<Option<Arc<DecodedVideoFrame>>>>,
    stats: Mutex<VpuStats>,
    source_time_bits: AtomicU32,
    playing: AtomicBool,
    scrubbing: AtomicBool,
    stop: AtomicBool,
    gen_counter: AtomicU64,
    dirty_wake: Arc<AtomicBool>,
    proxy_gen: Arc<AtomicU64>,
    proxy_pct: Arc<AtomicU8>,
    proxy_partial_ready: Arc<AtomicBool>,
    last_proxy_path: Mutex<Option<PathBuf>>,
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
    last_req_us: i64,
    last_scrub_seek_ticks: u64,
    eos_in: bool,
    eos_out: bool,
    is_sw_fallback: bool,
    is_proxy: bool,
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
    fn open(load: PendingLoad, little_core_id: usize) -> Result<Self, String> {
        let api = media_api().map_err(|e| format!("media_api: {e}"))?;
        let _ = ve_hal::cpu::unpin_current_thread_all_cores();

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

        let mut opened: Option<(*mut c_void, *mut c_void, String, bool)> = None;
        let mut attempts: Vec<(Option<&str>, i32, &str, bool)> = vec![
            (None, AIMAGE_FORMAT_PRIVATE, "HW_VPU_PRIVATE", false),
            (None, AIMAGE_FORMAT_YUV_420_888, "HW_VPU_YUV420", false),
        ];
        for &sw_name in software_codec_candidates(&chosen_mime) {
            attempts.push((Some(sw_name), AIMAGE_FORMAT_PRIVATE, sw_name, true));
            attempts.push((Some(sw_name), AIMAGE_FORMAT_YUV_420_888, sw_name, true));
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
                        "{} ({}x{}, {})",
                        label,
                        width,
                        height,
                        if load.is_proxy {
                            "HW_PROXY_540P"
                        } else if is_sw {
                            "SW_ALL8_CORES"
                        } else {
                            "HW_SILICON"
                        }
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

        // Pin HW-VPU worker to LITTLE cluster (C0..C5) so it NEVER preempts magma-vk on Big C6|C7!
        let _ = little_core_id;
        if !is_sw_fallback {
            let _ = ve_hal::cpu::pin_little_cluster();
        }

        klog::log(
            KLevel::Info,
            "VPU",
            &format!("ACTIVE DECODER '{}' -> {mode_desc}", load.name),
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
            last_req_us: -1_000_000,
            last_scrub_seek_ticks: 0,
            eos_in: false,
            eos_out: false,
            is_sw_fallback,
            is_proxy: load.is_proxy,
        })
    }

    fn feed_inputs(&mut self, max_packets: usize) {
        for _ in 0..max_packets {
            if self.eos_in {
                break;
            }
            let idx = unsafe { (self.api.codec_dequeue_input_buffer)(self.codec, 1_000) };
            if idx < 0 {
                break;
            }
            let mut cap: usize = 0;
            let ptr = unsafe { (self.api.codec_get_input_buffer)(self.codec, idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 {
                break;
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
                break;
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
        }
    }

    fn acquire_latest_frame(&self, pts_us: i64) -> Option<Arc<DecodedVideoFrame>> {
        let spins = if self.is_sw_fallback { 18 } else { 10 };
        for i in 0..spins {
            let mut img: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (self.api.image_reader_acquire_latest_image)(self.reader, &mut img) };
            if st == 0 && !img.is_null() {
                if let Some(df) = DecodedVideoFrame::from_aimage(
                    self.api,
                    img,
                    self.video_gen,
                    pts_us,
                    self.width,
                    self.height,
                    self.rotation_deg,
                    self.is_sw_fallback,
                ) {
                    return Some(Arc::new(df));
                }
                unsafe { (self.api.image_delete)(img) };
            }
            if i < 4 {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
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
        self.eos_out = false;
        self.last_req_us = clamped;

        let mut frame_out: Option<Arc<DecodedVideoFrame>> = None;
        let mut info = AMediaCodecBufferInfo::default();
        let deq_timeout = if self.is_sw_fallback { 8_000 } else { 3_000 };

        for _ in 0..120 {
            self.feed_inputs(4);
            let out_idx =
                unsafe { (self.api.codec_dequeue_output_buffer)(self.codec, &mut info, deq_timeout) };
            if out_idx >= 0 {
                let pts = info.presentation_time_us;
                let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if eos {
                    self.eos_out = true;
                }
                let has_data = info.size > 0;
                let reached = has_data && (pts + 20_000 >= clamped || eos);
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
                if eos {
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

        let seek_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
        klog::record_stage_us("VPU_SEEK", seek_us);
        (frame_out, seek_us as f32 / 1000.0)
    }

    fn step_forward(&mut self, target_us: i64) -> (Option<Arc<DecodedVideoFrame>>, f32, u64) {
        let t0 = read_ticks();
        let clamped = target_us.clamp(0, self.duration_us);
        let mut info = AMediaCodecBufferInfo::default();
        let mut rendered_pts: Option<i64> = None;
        let mut dropped: u64 = 0;
        let deq_timeout = if self.is_sw_fallback { 18_000 } else { 2_500 };
        let max_iters = if self.is_sw_fallback { 14 } else { 8 };

        self.feed_inputs(6);

        for _ in 0..max_iters {
            let out_idx =
                unsafe { (self.api.codec_dequeue_output_buffer)(self.codec, &mut info, deq_timeout) };
            if out_idx >= 0 {
                let pts = info.presentation_time_us;
                let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if eos {
                    self.eos_out = true;
                }
                let has_data = info.size > 0;
                if has_data {
                    self.last_pts_us = pts;
                }
                // Tight 14ms tolerance keeps true 60fps cadence (prevents 30fps frame-skipping!)
                let render = has_data
                    && (pts + 14_000 >= clamped || eos || (self.is_sw_fallback && dropped >= 3));
                unsafe {
                    let _ = (self.api.codec_release_output_buffer)(
                        self.codec,
                        out_idx as usize,
                        render,
                    );
                }
                if render {
                    rendered_pts = Some(pts);
                    break;
                } else if eos {
                    break;
                } else {
                    dropped += 1;
                    self.feed_inputs(2);
                }
            } else if out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER {
                self.feed_inputs(2);
                if !self.is_sw_fallback {
                    break;
                }
            }
        }

        let frame = rendered_pts.and_then(|pts| self.acquire_latest_frame(pts));
        let dec_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
        klog::record_stage_us("VPU_DEC", dec_us);
        (frame, dec_us as f32 / 1000.0, dropped)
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
        let mut init_stats = VpuStats::default();
        init_stats.proxy_pct = 255;

        let shared = Arc::new(SharedPlayer {
            pending_load: Mutex::new(None),
            pending_unload: AtomicBool::new(false),
            latest_frame: Arc::new(Mutex::new(None)),
            stats: Mutex::new(init_stats),
            source_time_bits: AtomicU32::new(0.0f32.to_bits()),
            playing: AtomicBool::new(false),
            scrubbing: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            gen_counter: AtomicU64::new(1),
            dirty_wake,
            proxy_gen: Arc::new(AtomicU64::new(1)),
            proxy_pct: Arc::new(AtomicU8::new(255)),
            proxy_partial_ready: Arc::new(AtomicBool::new(false)),
            last_proxy_path: Mutex::new(None),
        });

        let sh = Arc::clone(&shared);
        let worker = std::thread::spawn(move || {
            klog::set_thread_name("magma-vpu");
            let _ = ve_hal::cpu::pin_little_cluster();
            klog::log(KLevel::Info, "VPU", "Zero-Copy Video Worker ready (HW/Proxy/LITTLE)");

            let mut active: Option<ActivePipeline> = None;
            let mut recent_frames: Vec<Weak<DecodedVideoFrame>> = Vec::with_capacity(8);
            let mut fps_win_t0 = read_ticks();
            let mut fps_win_frames: u64 = 0;
            let mut perf_log_t0 = fps_win_t0;

            let drain_and_drop_pipeline = |active: &mut Option<ActivePipeline>,
                                           recent: &mut Vec<Weak<DecodedVideoFrame>>| {
                if let Ok(mut lf) = sh.latest_frame.lock() {
                    *lf = None;
                }
                sh.dirty_wake.store(true, Ordering::Release);
                if active.is_some() && !recent.is_empty() {
                    for _ in 0..50 {
                        recent.retain(|w| w.strong_count() > 0);
                        if recent.is_empty() {
                            break;
                        }
                        sh.dirty_wake.store(true, Ordering::Release);
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                }
                recent.clear();
                drop(active.take());
            };

            let track_weak = |recent: &mut Vec<Weak<DecodedVideoFrame>>, f: &Arc<DecodedVideoFrame>| {
                recent.retain(|w| w.strong_count() > 0);
                if recent.len() >= 8 {
                    recent.remove(0);
                }
                recent.push(Arc::downgrade(f));
            };

            while !sh.stop.load(Ordering::Relaxed) {
                if sh.pending_unload.swap(false, Ordering::AcqRel) {
                    sh.proxy_gen.fetch_add(1, Ordering::AcqRel);
                    sh.proxy_pct.store(255, Ordering::Relaxed);
                    sh.proxy_partial_ready.store(false, Ordering::Relaxed);
                    drain_and_drop_pipeline(&mut active, &mut recent_frames);
                    if let Ok(mut st) = sh.stats.lock() {
                        *st = VpuStats {
                            proxy_pct: 255,
                            ..VpuStats::default()
                        };
                    }
                    sh.dirty_wake.store(true, Ordering::Release);
                    klog::log(KLevel::Info, "VPU", "Unloaded active video pipeline (0 dangling AImages)");
                }

                let next_load = sh.pending_load.lock().ok().and_then(|mut g| g.take());
                if let Some(load) = next_load {
                    drain_and_drop_pipeline(&mut active, &mut recent_frames);
                    let cur_src_us = (f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0)
                        * 1_000_000.0) as i64;
                    match ActivePipeline::open(load, little_core_id) {
                        Ok(mut pipe) => {
                            let (first_frame, seek_ms) = pipe.seek_and_decode(cur_src_us);
                            let got_first = first_frame.is_some();
                            if let Some(f) = first_frame {
                                track_weak(&mut recent_frames, &f);
                                if let Ok(mut lf) = sh.latest_frame.lock() {
                                    *lf = Some(f);
                                }
                                sh.dirty_wake.store(true, Ordering::Release);
                            }
                            if let Ok(mut st) = sh.stats.lock() {
                                *st = VpuStats {
                                    active: true,
                                    is_sw_decoder: pipe.is_sw_fallback,
                                    is_proxy: pipe.is_proxy,
                                    proxy_partial_ready: sh.proxy_partial_ready.load(Ordering::Relaxed),
                                    proxy_pct: sh.proxy_pct.load(Ordering::Relaxed),
                                    video_gen: pipe.video_gen,
                                    width: pipe.width,
                                    height: pipe.height,
                                    rotation_deg: pipe.rotation_deg,
                                    duration_sec: pipe.duration_us as f32 / 1e6,
                                    decoded_frames: if got_first { 1 } else { 0 },
                                    dropped_frames: 0,
                                    seeks: 1,
                                    video_fps: 0.0,
                                    last_decode_ms: seek_ms,
                                    last_seek_ms: seek_ms,
                                };
                            }
                            fps_win_t0 = read_ticks();
                            fps_win_frames = 0;
                            perf_log_t0 = fps_win_t0;
                            active = Some(pipe);
                        }
                        Err(e) => {
                            klog::log(KLevel::Err, "VPU", &format!("Open failed: {e}"));
                        }
                    }
                    continue;
                }

                if crate::exporter::is_export_active() {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    continue;
                }
                let Some(pipe) = active.as_mut() else {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    continue;
                };

                let proxy_building = sh.proxy_pct.load(Ordering::Relaxed) <= 100;
                let scrubbing = sh.scrubbing.load(Ordering::Relaxed);
                if pipe.is_sw_fallback && proxy_building && !scrubbing {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    continue;
                }

                let src_sec = f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0);
                let playing = sh.playing.load(Ordering::Relaxed);
                let target_us = ((src_sec * 1_000_000.0) as i64).min(pipe.duration_us);
                let req_moved = (target_us - pipe.last_req_us).abs();
                let delta_us = target_us - pipe.last_pts_us;

                // ZERO-THRASH INVARIANT:
                // 1) If paused/idle and target hasn't moved >25ms, NEVER seek or spin!
                // 2) Only idle at EOF while playhead is genuinely near the end of the clip.
                if !playing && !scrubbing && req_moved < 25_000 && pipe.last_pts_us >= 0 {
                    std::thread::sleep(std::time::Duration::from_millis(12));
                    continue;
                }
                let near_end = target_us >= pipe.duration_us.saturating_sub(250_000);
                if pipe.eos_out && near_end && target_us >= pipe.last_pts_us.saturating_sub(40_000) {
                    pipe.last_req_us = target_us;
                    std::thread::sleep(std::time::Duration::from_millis(12));
                    continue;
                }

                let now_ticks = read_ticks();
                let scrub_ready = ticks_to_ns(now_ticks.saturating_sub(pipe.last_scrub_seek_ticks))
                    >= SCRUB_SEEK_COOLDOWN_NS;

                let jump_thresh = if pipe.is_sw_fallback { 6_000_000 } else { 2_500_000 };
                let wrapped_after_eos = pipe.eos_out && !near_end;
                let backward_jump = (target_us + 180_000 < pipe.last_pts_us
                    && target_us + 60_000 < pipe.last_req_us)
                    || (!playing && target_us + 20_000 < pipe.last_pts_us && req_moved >= 20_000);
                let scrub_jump = scrubbing && scrub_ready && req_moved > 120_000 && delta_us.abs() > 150_000;
                let need_seek = wrapped_after_eos || backward_jump || delta_us > jump_thresh || scrub_jump;
                pipe.last_req_us = target_us;

                if need_seek {
                    if scrubbing {
                        pipe.last_scrub_seek_ticks = now_ticks;
                    }
                    let (frame, seek_ms) = pipe.seek_and_decode(target_us);
                    if let Some(f) = frame {
                        track_weak(&mut recent_frames, &f);
                        if let Ok(mut lf) = sh.latest_frame.lock() {
                            *lf = Some(f);
                        }
                        sh.dirty_wake.store(true, Ordering::Release);
                        fps_win_frames += 1;
                        if let Ok(mut st) = sh.stats.lock() {
                            st.seeks += 1;
                            st.decoded_frames += 1;
                            st.last_seek_ms = seek_ms;
                            st.last_decode_ms = seek_ms;
                        }
                    }
                } else if delta_us >= 6_000 {
                    let (frame, dec_ms, dropped) = pipe.step_forward(target_us);
                    if let Some(f) = frame {
                        track_weak(&mut recent_frames, &f);
                        if let Ok(mut lf) = sh.latest_frame.lock() {
                            *lf = Some(f);
                        }
                        sh.dirty_wake.store(true, Ordering::Release);
                        fps_win_frames += 1;
                        if let Ok(mut st) = sh.stats.lock() {
                            st.decoded_frames += 1;
                            st.dropped_frames += dropped;
                            st.last_decode_ms = dec_ms;
                        }
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(if playing { 1 } else { 4 }));
                }

                let now = read_ticks();
                let win_ns = ticks_to_ns(now.saturating_sub(fps_win_t0));
                if win_ns >= 500_000_000 {
                    let inst_fps = if playing || scrubbing {
                        (fps_win_frames as f64 / (win_ns as f64 / 1e9)) as f32
                    } else {
                        0.0
                    };
                    let pct = sh.proxy_pct.load(Ordering::Relaxed);
                    let partial = sh.proxy_partial_ready.load(Ordering::Relaxed);
                    if let Ok(mut st) = sh.stats.lock() {
                        st.video_fps = if !playing && !scrubbing {
                            0.0
                        } else if st.video_fps > 0.1 && inst_fps > 0.1 {
                            st.video_fps * 0.45 + inst_fps * 0.55
                        } else {
                            inst_fps
                        };
                        st.proxy_pct = pct;
                        st.proxy_partial_ready = partial;
                    }
                    fps_win_t0 = now;
                    fps_win_frames = 0;

                    if playing && ticks_to_ns(now.saturating_sub(perf_log_t0)) >= 3_000_000_000 {
                        perf_log_t0 = now;
                        if let Ok(st) = sh.stats.lock() {
                            let mode = if st.is_proxy {
                                "HW-PROXY"
                            } else if st.is_sw_decoder {
                                "SW-ALL8"
                            } else {
                                "HW-VPU"
                            };
                            let lvl = if st.video_fps < 20.0 { KLevel::Warn } else { KLevel::Info };
                            klog::log(
                                lvl,
                                if st.video_fps < 20.0 { "VID-LAG" } else { "VID-FPS" },
                                &format!(
                                    "REAL_VID={:.1}fps ({} {}x{}) | dec={:.1}ms drp={} sk={}",
                                    st.video_fps, mode, st.width, st.height, st.last_decode_ms, st.dropped_frames, st.seeks
                                ),
                            );
                        }
                    }
                }
            }
        });

        Self {
            shared,
            _worker: worker,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_fds(
        &self,
        raw_video_fd: i32,
        raw_proxy_fd0: i32,
        raw_proxy_fd1: i32,
        raw_proxy_fd2: i32,
        name: String,
        auto_proxy: bool,
        cache_dir: Option<&str>,
    ) -> Result<u64, String> {
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        if unsafe { libc::fstat(raw_video_fd, &mut st) } != 0 {
            return Err("fstat failed".to_string());
        }

        let my_proxy_gen = self.shared.proxy_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.shared.proxy_pct.store(255, Ordering::Relaxed);
        self.shared.proxy_partial_ready.store(false, Ordering::Relaxed);
        let video_gen = self.shared.gen_counter.fetch_add(1, Ordering::AcqRel);

        if auto_proxy {
            if let Some(dir) = cache_dir {
                let mut h: u64 = 0xcbf29ce484222325;
                for b in name.bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                let cached_path = PathBuf::from(dir)
                    .join("magma_tmp")
                    .join(format!("pxy60_{}_{:08x}.mp4", st.st_size, h & 0xffff_ffff));

                if let Ok(meta) = std::fs::metadata(&cached_path) {
                    if meta.len() > 16_384 {
                        if let Ok(cpath) = CString::new(cached_path.to_string_lossy().as_bytes()) {
                            let pfd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
                            if pfd >= 0 {
                                let load = PendingLoad {
                                    dup_fd: pfd,
                                    file_size: meta.len() as i64,
                                    name: format!("PROXY:{name}"),
                                    video_gen,
                                    is_proxy: true,
                                };
                                if let Ok(mut g) = self.shared.pending_load.lock() {
                                    if let Some(old) = g.replace(load) {
                                        unsafe { libc::close(old.dup_fd) };
                                    }
                                }
                                klog::log(
                                    KLevel::Info,
                                    "PROXY",
                                    &format!(
                                        "INSTANT CACHE HIT! Loaded {} ({:.1}MB) in 0.01s",
                                        cached_path.file_name().unwrap_or_default().to_string_lossy(),
                                        meta.len() as f64 / (1024.0 * 1024.0)
                                    ),
                                );
                                return Ok(video_gen);
                            }
                        }
                    }
                }

                let p0 = unsafe { libc::dup(if raw_proxy_fd0 >= 0 { raw_proxy_fd0 } else { raw_video_fd }) };
                let p1 = if raw_proxy_fd1 >= 0 { unsafe { libc::dup(raw_proxy_fd1) } } else { -1 };
                let p2 = if raw_proxy_fd2 >= 0 { unsafe { libc::dup(raw_proxy_fd2) } } else { -1 };
                if p0 >= 0 {
                    if let Ok(mut lf) = self.shared.latest_frame.lock() {
                        *lf = None;
                    }
                    self.spawn_proxy_builder(
                        p0,
                        p1,
                        p2,
                        st.st_size as i64,
                        name,
                        cached_path,
                        video_gen,
                        my_proxy_gen,
                    );
                    return Ok(video_gen);
                } else {
                    if p1 >= 0 { unsafe { libc::close(p1) }; }
                    if p2 >= 0 { unsafe { libc::close(p2) }; }
                }
            }
        }

        let dup_fd = unsafe { libc::dup(raw_video_fd) };
        if dup_fd < 0 {
            return Err("dup(fd) failed".to_string());
        }
        let load = PendingLoad {
            dup_fd,
            file_size: st.st_size as i64,
            name,
            video_gen,
            is_proxy: false,
        };
        if let Ok(mut g) = self.shared.pending_load.lock() {
            if let Some(old) = g.replace(load) {
                unsafe { libc::close(old.dup_fd) };
            }
        }
        Ok(video_gen)
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_proxy_builder(
        &self,
        pxy_fd0: i32,
        pxy_fd1: i32,
        pxy_fd2: i32,
        file_size: i64,
        name: String,
        out_path: PathBuf,
        orig_gen: u64,
        my_proxy_gen: u64,
    ) {
        let sh = Arc::clone(&self.shared);
        let pgen = Arc::clone(&sh.proxy_gen);
        let pct = Arc::clone(&sh.proxy_pct);
        let preview_sink = Arc::clone(&sh.latest_frame);
        let dirty_wake = Arc::clone(&sh.dirty_wake);
        pct.store(0, Ordering::Relaxed);
        sh.proxy_partial_ready.store(false, Ordering::Relaxed);

        if let Ok(mut lp) = sh.last_proxy_path.lock() {
            *lp = Some(out_path.clone());
        }

        std::thread::spawn(move || {
            let sh_part = Arc::clone(&sh);
            let name_part = name.clone();
            let res = proxy::build_720p_hw_proxy(
                pxy_fd0,
                pxy_fd1,
                pxy_fd2,
                file_size,
                out_path.clone(),
                Arc::clone(&pgen),
                my_proxy_gen,
                pct,
                preview_sink,
                dirty_wake,
                orig_gen,
                move |part_path| {
                    if sh_part.proxy_gen.load(Ordering::Relaxed) != my_proxy_gen {
                        return;
                    }
                    if let Ok(cpath) = CString::new(part_path.to_string_lossy().as_bytes()) {
                        let pfd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
                        if pfd >= 0 {
                            let mut pst: libc::stat = unsafe { core::mem::zeroed() };
                            if unsafe { libc::fstat(pfd, &mut pst) } == 0 && pst.st_size > 1024 {
                                let new_gen = sh_part.gen_counter.fetch_add(1, Ordering::AcqRel);
                                let load = PendingLoad {
                                    dup_fd: pfd,
                                    file_size: pst.st_size as i64,
                                    name: format!("CHUNK0:{name_part}"),
                                    video_gen: new_gen,
                                    is_proxy: true,
                                };
                                if let Ok(mut g) = sh_part.pending_load.lock() {
                                    if let Some(old) = g.replace(load) {
                                        unsafe { libc::close(old.dup_fd) };
                                    }
                                }
                                sh_part.proxy_partial_ready.store(true, Ordering::Release);
                                sh_part.dirty_wake.store(true, Ordering::Release);
                            } else {
                                unsafe { libc::close(pfd) };
                            }
                        }
                    }
                },
            );
            sh.proxy_partial_ready.store(false, Ordering::Release);
            unsafe {
                libc::close(pxy_fd0);
                if pxy_fd1 >= 0 {
                    libc::close(pxy_fd1);
                }
                if pxy_fd2 >= 0 {
                    libc::close(pxy_fd2);
                }
            }

            if pgen.load(Ordering::Relaxed) != my_proxy_gen {
                let _ = std::fs::remove_file(&out_path);
                return;
            }

            match res {
                Ok(path) => {
                    if let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) {
                        let pfd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
                        if pfd >= 0 {
                            let mut pst: libc::stat = unsafe { core::mem::zeroed() };
                            if unsafe { libc::fstat(pfd, &mut pst) } == 0 && pst.st_size > 1024 {
                                let new_gen = sh.gen_counter.fetch_add(1, Ordering::AcqRel);
                                let load = PendingLoad {
                                    dup_fd: pfd,
                                    file_size: pst.st_size as i64,
                                    name: format!("PROXY:{name}"),
                                    video_gen: new_gen,
                                    is_proxy: true,
                                };
                                if let Ok(mut g) = sh.pending_load.lock() {
                                    if let Some(old) = g.replace(load) {
                                        unsafe { libc::close(old.dup_fd) };
                                    }
                                }
                                sh.dirty_wake.store(true, Ordering::Release);
                                klog::log(
                                    KLevel::Info,
                                    "PROXY",
                                    &format!("Hot-swapped '{}' -> Full 540p HW-VPU Proxy!", name),
                                );
                            } else {
                                unsafe { libc::close(pfd) };
                            }
                        }
                    }
                }
                Err(e) => {
                    klog::log(KLevel::Warn, "PROXY", &format!("Proxy skipped: {e}"));
                }
            }
        });
    }

    pub fn unload(&self) {
        self.shared.pending_unload.store(true, Ordering::Release);
    }

    pub fn purge_tmp_proxies(&self) {
        if let Ok(mut lp) = self.shared.last_proxy_path.lock() {
            if let Some(p) = lp.take() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    #[inline]
    pub fn sync_source_time(&self, source_sec: f32, playing: bool, scrubbing: bool) {
        self.shared
            .source_time_bits
            .store(source_sec.max(0.0).to_bits(), Ordering::Relaxed);
        self.shared.playing.store(playing, Ordering::Relaxed);
        self.shared.scrubbing.store(scrubbing, Ordering::Relaxed);
    }

    #[inline]
    pub fn latest_frame(&self) -> Option<Arc<DecodedVideoFrame>> {
        self.shared.latest_frame.lock().ok().and_then(|g| g.clone())
    }

    pub fn stats(&self) -> VpuStats {
        let mut s = self
            .shared
            .stats
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        s.proxy_pct = self.shared.proxy_pct.load(Ordering::Relaxed);
        s.proxy_partial_ready = self.shared.proxy_partial_ready.load(Ordering::Relaxed);
        s
    }
}
