use crate::ndk_media::{
    AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    MediaNdkApi, media_api,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_NONE: i32 = 10;
const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;

const RING_CAP: usize = 65_536;
const RING_MASK: usize = RING_CAP - 1;
const PREROLL_SAMPLES: usize = 6_144; // ~70ms stereo @ 44.1kHz -> 0 underruns, instant post-cut response!

type AAudioDataCb = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32) -> i32;
type AAudioErrorCb = unsafe extern "C" fn(*mut c_void, *mut c_void, i32);

struct AAudioApi {
    _lib: *mut c_void,
    create_builder: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    delete_builder: unsafe extern "C" fn(*mut c_void) -> i32,
    set_direction: unsafe extern "C" fn(*mut c_void, i32),
    set_sharing_mode: unsafe extern "C" fn(*mut c_void, i32),
    set_sample_rate: unsafe extern "C" fn(*mut c_void, i32),
    set_channel_count: unsafe extern "C" fn(*mut c_void, i32),
    set_format: unsafe extern "C" fn(*mut c_void, i32),
    set_perf_mode: unsafe extern "C" fn(*mut c_void, i32),
    set_data_callback: unsafe extern "C" fn(*mut c_void, AAudioDataCb, *mut c_void),
    set_error_callback: Option<unsafe extern "C" fn(*mut c_void, AAudioErrorCb, *mut c_void)>,
    open_stream: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    request_start: unsafe extern "C" fn(*mut c_void) -> i32,
    request_stop: unsafe extern "C" fn(*mut c_void) -> i32,
    close_stream: unsafe extern "C" fn(*mut c_void) -> i32,
    get_sample_rate: unsafe extern "C" fn(*mut c_void) -> i32,
    get_channel_count: unsafe extern "C" fn(*mut c_void) -> i32,
    get_frames_per_burst: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    set_buffer_size_in_frames: Option<unsafe extern "C" fn(*mut c_void, i32) -> i32>,
    get_xrun_count: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
}

unsafe impl Send for AAudioApi {}
unsafe impl Sync for AAudioApi {}

static AAUDIO_API: OnceLock<Result<AAudioApi, &'static str>> = OnceLock::new();

unsafe fn load_aa<T>(lib: *mut c_void, name: &CStr) -> Result<T, &'static str> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        return Err("dlsym_missing_aaudio_symbol");
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

unsafe fn load_aa_opt<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() { None } else { Some(unsafe { core::mem::transmute_copy(&ptr) }) }
}

fn aaudio_api() -> Result<&'static AAudioApi, &'static str> {
    let res = AAUDIO_API.get_or_init(|| unsafe {
        let lib = libc::dlopen(c"libaaudio.so".as_ptr(), libc::RTLD_NOW);
        if lib.is_null() {
            return Err("dlopen_libaaudio_failed");
        }
        let loaded = (|| -> Result<AAudioApi, &'static str> {
            Ok(AAudioApi {
                _lib: lib,
                create_builder: load_aa(lib, c"AAudio_createStreamBuilder")?,
                delete_builder: load_aa(lib, c"AAudioStreamBuilder_delete")?,
                set_direction: load_aa(lib, c"AAudioStreamBuilder_setDirection")?,
                set_sharing_mode: load_aa(lib, c"AAudioStreamBuilder_setSharingMode")?,
                set_sample_rate: load_aa(lib, c"AAudioStreamBuilder_setSampleRate")?,
                set_channel_count: load_aa(lib, c"AAudioStreamBuilder_setChannelCount")?,
                set_format: load_aa(lib, c"AAudioStreamBuilder_setFormat")?,
                set_perf_mode: load_aa(lib, c"AAudioStreamBuilder_setPerformanceMode")?,
                set_data_callback: load_aa(lib, c"AAudioStreamBuilder_setDataCallback")?,
                set_error_callback: load_aa_opt(lib, c"AAudioStreamBuilder_setErrorCallback"),
                open_stream: load_aa(lib, c"AAudioStreamBuilder_openStream")?,
                request_start: load_aa(lib, c"AAudioStream_requestStart")?,
                request_stop: load_aa(lib, c"AAudioStream_requestStop")?,
                close_stream: load_aa(lib, c"AAudioStream_close")?,
                get_sample_rate: load_aa(lib, c"AAudioStream_getSampleRate")?,
                get_channel_count: load_aa(lib, c"AAudioStream_getChannelCount")?,
                get_frames_per_burst: load_aa_opt(lib, c"AAudioStream_getFramesPerBurst"),
                set_buffer_size_in_frames: load_aa_opt(lib, c"AAudioStream_setBufferSizeInFrames"),
                get_xrun_count: load_aa_opt(lib, c"AAudioStream_getXRunCount"),
            })
        })();
        if loaded.is_err() { libc::dlclose(lib); }
        loaded
    });
    res.as_ref().map_err(|e| *e)
}

/// Race-Free Lock-Free SPSC PCM Ring Buffer + Live PCM RMS VU Level + Disconnect Flag.
struct AudioRing {
    buf: Box<[AtomicI16]>,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
    flush_req: AtomicU64,
    flush_ack: AtomicU64,
    flush_target_pos: AtomicUsize,
    channels: AtomicU32,
    playing: AtomicBool,
    muted: AtomicBool,
    preroll_wait: AtomicBool,
    disconnected: AtomicBool,
    target_gain_bits: AtomicU32,
    cur_gain_bits: AtomicU32,
    vu_level_bits: AtomicU32,
    cb_underruns: AtomicU32,
}

impl AudioRing {
    fn new(channels: u32) -> Self {
        let mut v = Vec::with_capacity(RING_CAP);
        for _ in 0..RING_CAP {
            v.push(AtomicI16::new(0));
        }
        Self {
            buf: v.into_boxed_slice(),
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            flush_req: AtomicU64::new(0),
            flush_ack: AtomicU64::new(0),
            flush_target_pos: AtomicUsize::new(0),
            channels: AtomicU32::new(channels.clamp(1, 2)),
            playing: AtomicBool::new(false),
            muted: AtomicBool::new(false),
            preroll_wait: AtomicBool::new(true),
            disconnected: AtomicBool::new(false),
            target_gain_bits: AtomicU32::new(1.0f32.to_bits()),
            cur_gain_bits: AtomicU32::new(0.0f32.to_bits()),
            vu_level_bits: AtomicU32::new(0.0f32.to_bits()),
            cb_underruns: AtomicU32::new(0),
        }
    }

    #[inline]
    fn available_samples(&self) -> usize {
        let w = self.write_pos.load(Ordering::Acquire);
        let r = if self.flush_req.load(Ordering::Acquire) != self.flush_ack.load(Ordering::Acquire) {
            self.flush_target_pos.load(Ordering::Acquire)
        } else {
            self.read_pos.load(Ordering::Acquire)
        };
        w.wrapping_sub(r)
    }

    #[inline]
    fn free_samples(&self) -> usize {
        RING_CAP.saturating_sub(self.available_samples())
    }

    fn push_samples(&self, samples: &[i16]) -> usize {
        let free = self.free_samples();
        let take = samples.len().min(free);
        if take == 0 {
            return 0;
        }
        let w = self.write_pos.load(Ordering::Relaxed);
        for (i, &s) in samples[..take].iter().enumerate() {
            self.buf[(w.wrapping_add(i)) & RING_MASK].store(s, Ordering::Relaxed);
        }
        self.write_pos.store(w.wrapping_add(take), Ordering::Release);
        take
    }

    /// Snapshot current write_pos BEFORE decoding post-seek audio so callback only discards stale samples!
    fn request_flush_stale(&self) {
        let w = self.write_pos.load(Ordering::Relaxed);
        self.flush_target_pos.store(w, Ordering::Release);
        self.preroll_wait.store(true, Ordering::Release);
        self.flush_req.fetch_add(1, Ordering::Release);
    }
}

unsafe extern "C" fn aaudio_error_callback(_stream: *mut c_void, user_data: *mut c_void, _error: i32) {
    if !user_data.is_null() {
        let ring = unsafe { &*(user_data as *const AudioRing) };
        ring.disconnected.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn aaudio_data_callback(
    _stream: *mut c_void,
    user_data: *mut c_void,
    audio_data: *mut c_void,
    num_frames: i32,
) -> i32 {
    if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    let ring = unsafe { &*(user_data as *const AudioRing) };
    let ch = ring.channels.load(Ordering::Relaxed).clamp(1, 2) as usize;
    let nf = num_frames as usize;
    let out = unsafe { core::slice::from_raw_parts_mut(audio_data as *mut i16, nf * ch) };

    let mut cur_gain = f32::from_bits(ring.cur_gain_bits.load(Ordering::Relaxed));
    let req = ring.flush_req.load(Ordering::Acquire);
    let ack = ring.flush_ack.load(Ordering::Relaxed);
    if req != ack {
        let tgt_r = ring.flush_target_pos.load(Ordering::Acquire);
        ring.read_pos.store(tgt_r, Ordering::Release);
        ring.flush_ack.store(req, Ordering::Release);
        cur_gain = 0.0;
    }

    let playing = ring.playing.load(Ordering::Relaxed);
    let muted = ring.muted.load(Ordering::Relaxed);
    let tgt_gain = if playing && !muted {
        f32::from_bits(ring.target_gain_bits.load(Ordering::Relaxed)).clamp(0.0, 2.0)
    } else {
        0.0
    };

    if !playing && cur_gain <= 0.0005 {
        out.fill(0);
        ring.cur_gain_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        ring.vu_level_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    let r = ring.read_pos.load(Ordering::Relaxed);
    let w = ring.write_pos.load(Ordering::Acquire);
    let avail_samples = w.wrapping_sub(r);
    if ring.preroll_wait.load(Ordering::Acquire) {
        if avail_samples < PREROLL_SAMPLES {
            out.fill(0);
            ring.cur_gain_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
            ring.vu_level_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }
        ring.preroll_wait.store(false, Ordering::Release);
    }

    let avail_frames = avail_samples / ch;
    let pop_frames = avail_frames.min(nf);
    if pop_frames < nf && playing {
        ring.cb_underruns.fetch_add(1, Ordering::Relaxed);
    }

    let ramp_step = 0.008f32;
    let mut sum_sq: f32 = 0.0;
    for f in 0..pop_frames {
        let diff = tgt_gain - cur_gain;
        if diff.abs() <= ramp_step {
            cur_gain = tgt_gain;
        } else {
            cur_gain += diff.signum() * ramp_step;
        }
        let edge_g = if pop_frames < nf && f + 16 >= pop_frames {
            cur_gain * ((pop_frames - f) as f32 / 16.0)
        } else {
            cur_gain
        };
        let base = f * ch;
        for c in 0..ch {
            let s = ring.buf[r.wrapping_add(base + c) & RING_MASK].load(Ordering::Relaxed) as f32;
            let scaled = (s * edge_g).clamp(-32768.0, 32767.0);
            let norm_s = scaled * (1.0 / 32768.0);
            sum_sq += norm_s * norm_s;
            out[base + c] = scaled as i16;
        }
    }

    if pop_frames < nf {
        out[pop_frames * ch..].fill(0);
        if playing { cur_gain = 0.0; }
    }

    let prev_vu = f32::from_bits(ring.vu_level_bits.load(Ordering::Relaxed));
    let next_vu = if pop_frames > 0 && !muted {
        let rms = (sum_sq / ((pop_frames * ch) as f32)).sqrt();
        let db = 20.0 * rms.max(1e-5).log10();
        let target_vu = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        if target_vu >= prev_vu { target_vu } else { (prev_vu * 0.78).max(target_vu) }
    } else {
        prev_vu * 0.72
    };

    ring.read_pos.store(r.wrapping_add(pop_frames * ch), Ordering::Release);
    ring.cur_gain_bits.store(cur_gain.to_bits(), Ordering::Relaxed);
    ring.vu_level_bits.store(next_vu.to_bits(), Ordering::Relaxed);
    AAUDIO_CALLBACK_RESULT_CONTINUE
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStats {
    pub active: bool,
    pub sample_rate: u32,
    pub channels: u32,
    pub xruns: u32,
    pub playing: bool,
    pub vu_level: f32,
}

struct PendingAudio {
    dup_fd: c_int,
    file_size: i64,
    name: String,
}

struct SharedAudio {
    pending_load: Mutex<Option<PendingAudio>>,
    pending_unload: AtomicBool,
    stats: Mutex<AudioStats>,
    source_time_bits: AtomicU32,
    gain_bits: AtomicU32,
    playing: AtomicBool,
    muted: AtomicBool,
    has_clip: AtomicBool,
    stop: AtomicBool,
}

struct ActiveAudio {
    m_api: &'static MediaNdkApi,
    a_api: &'static AAudioApi,
    dup_fd: c_int,
    extractor: *mut c_void,
    codec: *mut c_void,
    stream: *mut c_void,
    ring: Arc<AudioRing>,
    ring_raw: *const AudioRing,
    codec_sr: i32,
    codec_ch: i32,
    stream_sr: i32,
    stream_ch: i32,
    duration_us: i64,
    last_pts_us: i64,
    eos_in: bool,
    eos_out: bool,
    resamp_frac: f64,
    prev_frame: [i16; 2],
    scratch_in: Vec<i16>,
    scratch_out: Vec<i16>,
}

fn open_aaudio_stream(
    a_api: &'static AAudioApi,
    req_sr: i32,
    ring_raw: *const AudioRing,
) -> Result<(*mut c_void, i32, i32), String> {
    let mut builder: *mut c_void = core::ptr::null_mut();
    let bst = unsafe { (a_api.create_builder)(&mut builder) };
    if bst != 0 || builder.is_null() {
        return Err(format!("AAudio_createStreamBuilder err={bst}"));
    }
    unsafe {
        (a_api.set_direction)(builder, AAUDIO_DIRECTION_OUTPUT);
        (a_api.set_sharing_mode)(builder, AAUDIO_SHARING_MODE_SHARED);
        (a_api.set_sample_rate)(builder, req_sr);
        (a_api.set_channel_count)(builder, 2);
        (a_api.set_format)(builder, AAUDIO_FORMAT_PCM_I16);
        (a_api.set_perf_mode)(builder, AAUDIO_PERFORMANCE_MODE_NONE);
        (a_api.set_data_callback)(builder, aaudio_data_callback, ring_raw as *mut c_void);
        if let Some(set_err) = a_api.set_error_callback {
            set_err(builder, aaudio_error_callback, ring_raw as *mut c_void);
        }
    }
    let mut stream: *mut c_void = core::ptr::null_mut();
    let ost = unsafe { (a_api.open_stream)(builder, &mut stream) };
    unsafe { let _ = (a_api.delete_builder)(builder); }
    if ost != 0 || stream.is_null() {
        return Err(format!("AAudio openStream err={ost}"));
    }
    let stream_sr = unsafe { (a_api.get_sample_rate)(stream) }.max(8_000);
    let stream_ch = unsafe { (a_api.get_channel_count)(stream) }.clamp(1, 2);
    if let (Some(get_burst), Some(set_buf)) = (a_api.get_frames_per_burst, a_api.set_buffer_size_in_frames) {
        let burst = unsafe { get_burst(stream) };
        if burst > 0 { let _ = unsafe { set_buf(stream, burst * 4) }; }
    }
    let _ = unsafe { (a_api.request_start)(stream) };
    Ok((stream, stream_sr, stream_ch))
}

impl ActiveAudio {
    fn open(load: PendingAudio) -> Result<Self, String> {
        let m_api = media_api().map_err(|e| format!("media_api: {e}"))?;
        let a_api = aaudio_api().map_err(|e| format!("aaudio_api: {e}"))?;

        let extractor = unsafe { (m_api.extractor_new)() };
        if extractor.is_null() {
            unsafe { libc::close(load.dup_fd) };
            return Err("audio extractor_new null".to_string());
        }
        let st = unsafe { (m_api.extractor_set_data_source_fd)(extractor, load.dup_fd, 0, load.file_size) };
        if st != 0 {
            unsafe {
                (m_api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("audio setDataSourceFd err={st}"));
        }

        let track_count = unsafe { (m_api.extractor_get_track_count)(extractor) };
        let mut chosen_idx: Option<usize> = None;
        let mut chosen_fmt: *mut c_void = core::ptr::null_mut();
        let mut chosen_mime = String::new();

        for i in 0..track_count {
            let fmt = unsafe { (m_api.extractor_get_track_format)(extractor, i) };
            if fmt.is_null() { continue; }
            let mut mp: *const c_char = core::ptr::null();
            if unsafe { (m_api.format_get_string)(fmt, c"mime".as_ptr(), &mut mp) } && !mp.is_null() {
                let m = unsafe { CStr::from_ptr(mp) }.to_string_lossy().into_owned();
                if m.starts_with("audio/") {
                    chosen_idx = Some(i);
                    chosen_fmt = fmt;
                    chosen_mime = m;
                    break;
                }
            }
            unsafe { (m_api.format_delete)(fmt) };
        }

        let Some(tidx) = chosen_idx else {
            unsafe {
                (m_api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err("no audio track in video".to_string());
        };

        let mut sr: i32 = 48_000;
        let mut ch: i32 = 2;
        let mut dur_us: i64 = 10_000_000;
        unsafe {
            let _ = (m_api.format_get_int32)(chosen_fmt, c"sample-rate".as_ptr(), &mut sr);
            let _ = (m_api.format_get_int32)(chosen_fmt, c"channel-count".as_ptr(), &mut ch);
            let _ = (m_api.format_get_int64)(chosen_fmt, c"durationUs".as_ptr(), &mut dur_us);
            let _ = (m_api.extractor_select_track)(extractor, tidx);
        }
        sr = sr.clamp(8_000, 192_000);
        ch = ch.clamp(1, 2);

        let cmime = CString::new(chosen_mime.as_str()).map_err(|_| "bad audio mime".to_string())?;
        let codec = unsafe { (m_api.codec_create_decoder_by_type)(cmime.as_ptr()) };
        if codec.is_null() {
            unsafe {
                (m_api.format_delete)(chosen_fmt);
                (m_api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("no audio decoder for {chosen_mime}"));
        }
        let c_st = unsafe { (m_api.codec_configure)(codec, chosen_fmt, core::ptr::null_mut(), core::ptr::null_mut(), 0) };
        unsafe { (m_api.format_delete)(chosen_fmt) };
        if c_st != 0 || unsafe { (m_api.codec_start)(codec) } != 0 {
            unsafe {
                (m_api.codec_delete)(codec);
                (m_api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("audio codec configure/start err={c_st}"));
        }

        let ring = Arc::new(AudioRing::new(2));
        let ring_raw = Arc::into_raw(Arc::clone(&ring));

        let (stream, stream_sr, stream_ch) = match open_aaudio_stream(a_api, sr, ring_raw) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    drop(Arc::from_raw(ring_raw));
                    let _ = (m_api.codec_stop)(codec);
                    let _ = (m_api.codec_delete)(codec);
                    let _ = (m_api.extractor_delete)(extractor);
                    libc::close(load.dup_fd);
                }
                return Err(e);
            }
        };
        ring.channels.store(stream_ch as u32, Ordering::Relaxed);

        klog::log(
            KLevel::Info,
            "AAUDIO",
            &format!(
                "ACTIVE Callback-SPSC '{}' | src={}Hz/{}ch -> out={}Hz/{}ch (resamp={})",
                load.name, sr, ch, stream_sr, stream_ch, sr != stream_sr
            ),
        );

        Ok(Self {
            m_api,
            a_api,
            dup_fd: load.dup_fd,
            extractor,
            codec,
            stream,
            ring,
            ring_raw,
            codec_sr: sr,
            codec_ch: ch,
            stream_sr,
            stream_ch,
            duration_us: dur_us.max(100_000),
            last_pts_us: -1_000_000,
            eos_in: false,
            eos_out: false,
            resamp_frac: 0.0,
            prev_frame: [0, 0],
            scratch_in: Vec::with_capacity(8192),
            scratch_out: Vec::with_capacity(16384),
        })
    }

    fn reopen_stream(&mut self) -> Result<(), String> {
        self.ring.playing.store(false, Ordering::Relaxed);
        if !self.stream.is_null() {
            let old = self.stream;
            self.stream = core::ptr::null_mut();
            unsafe {
                let _ = (self.a_api.request_stop)(old);
                let _ = (self.a_api.close_stream)(old);
            }
        }
        self.ring.disconnected.store(false, Ordering::Release);
        let (stream, stream_sr, stream_ch) = open_aaudio_stream(self.a_api, self.codec_sr, self.ring_raw)?;
        self.stream = stream;
        self.stream_sr = stream_sr;
        self.stream_ch = stream_ch;
        self.ring.channels.store(stream_ch as u32, Ordering::Relaxed);
        self.ring.request_flush_stale();
        klog::log(
            KLevel::Info,
            "AAUDIO",
            &format!("Recovered stream after route disconnect -> {}Hz/{}ch", stream_sr, stream_ch),
        );
        Ok(())
    }

    fn seek_to(&mut self, target_us: i64) {
        let clamped = target_us.clamp(0, self.duration_us);
        self.ring.request_flush_stale();
        unsafe {
            let _ = (self.m_api.codec_flush)(self.codec);
            let _ = (self.m_api.extractor_seek_to)(self.extractor, clamped, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC);
        }
        self.eos_in = false;
        self.eos_out = false;
        self.last_pts_us = clamped;
        self.resamp_frac = 0.0;
        self.prev_frame = [0, 0];
    }

    fn buffered_us(&self) -> i64 {
        let ch = self.stream_ch.max(1) as usize;
        let frames = self.ring.available_samples() / ch;
        ((frames as i64) * 1_000_000) / (self.stream_sr.max(1) as i64)
    }

    fn feed_input(&mut self) {
        for _ in 0..4 {
            if self.eos_in { break; }
            let idx = unsafe { (self.m_api.codec_dequeue_input_buffer)(self.codec, 0) };
            if idx < 0 { break; }
            let mut cap = 0usize;
            let ptr = unsafe { (self.m_api.codec_get_input_buffer)(self.codec, idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 { break; }
            let sz = unsafe { (self.m_api.extractor_read_sample_data)(self.extractor, ptr, cap) };
            if sz < 0 {
                self.eos_in = true;
                unsafe {
                    let _ = (self.m_api.codec_queue_input_buffer)(
                        self.codec, idx as usize, 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                    );
                }
                break;
            }
            let pts = unsafe { (self.m_api.extractor_get_sample_time)(self.extractor) }.max(0) as u64;
            unsafe {
                let _ = (self.m_api.codec_queue_input_buffer)(self.codec, idx as usize, 0, sz as usize, pts, 0);
                let _ = (self.m_api.extractor_advance)(self.extractor);
            }
        }
    }

    fn resample_and_push(&mut self, raw_bytes: &[u8], sh: &SharedAudio) {
        let src_ch = self.codec_ch.clamp(1, 2) as usize;
        let dst_ch = self.stream_ch.clamp(1, 2) as usize;
        let src_frames = raw_bytes.len() / (2 * src_ch);
        if src_frames == 0 { return; }

        self.scratch_in.clear();
        self.scratch_in.reserve(src_frames * 2);
        if src_ch == 2 {
            for px in raw_bytes.chunks_exact(4) {
                self.scratch_in.push(i16::from_le_bytes([px[0], px[1]]));
                self.scratch_in.push(i16::from_le_bytes([px[2], px[3]]));
            }
        } else {
            for px in raw_bytes.chunks_exact(2) {
                let v = i16::from_le_bytes([px[0], px[1]]);
                self.scratch_in.push(v);
                self.scratch_in.push(v);
            }
        }

        self.scratch_out.clear();
        if self.codec_sr == self.stream_sr {
            if dst_ch == 2 {
                self.scratch_out.extend_from_slice(&self.scratch_in);
            } else {
                for f in 0..src_frames {
                    let mix = (self.scratch_in[f * 2] as i32 + self.scratch_in[f * 2 + 1] as i32) / 2;
                    self.scratch_out.push(mix as i16);
                }
            }
        } else {
            let ratio = self.codec_sr as f64 / self.stream_sr.max(1) as f64;
            let mut pos = self.resamp_frac;
            while pos < src_frames as f64 {
                let idx = pos.floor() as isize;
                let frac = (pos - idx as f64) as f32;
                let (l0, r0) = if idx < 0 {
                    (self.prev_frame[0] as f32, self.prev_frame[1] as f32)
                } else {
                    let i0 = (idx as usize).min(src_frames - 1);
                    (self.scratch_in[i0 * 2] as f32, self.scratch_in[i0 * 2 + 1] as f32)
                };
                let i1 = ((idx + 1).max(0) as usize).min(src_frames - 1);
                let l1 = self.scratch_in[i1 * 2] as f32;
                let r1 = self.scratch_in[i1 * 2 + 1] as f32;
                let l = (l0 + (l1 - l0) * frac).clamp(-32768.0, 32767.0) as i16;
                let r = (r0 + (r1 - r0) * frac).clamp(-32768.0, 32767.0) as i16;
                if dst_ch == 2 {
                    self.scratch_out.push(l);
                    self.scratch_out.push(r);
                } else {
                    self.scratch_out.push(((l as i32 + r as i32) / 2) as i16);
                }
                pos += ratio;
            }
            self.resamp_frac = pos - src_frames as f64;
        }

        self.prev_frame = [
            self.scratch_in[(src_frames - 1) * 2],
            self.scratch_in[(src_frames - 1) * 2 + 1],
        ];

        let mut pushed = 0usize;
        let mut retries = 0u32;
        while pushed < self.scratch_out.len() {
            let n = self.ring.push_samples(&self.scratch_out[pushed..]);
            if n == 0 {
                retries += 1;
                if retries >= 100
                    || sh.stop.load(Ordering::Relaxed)
                    || sh.pending_unload.load(Ordering::Acquire)
                    || !sh.playing.load(Ordering::Relaxed)
                    || self.ring.disconnected.load(Ordering::Acquire)
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            } else {
                pushed += n;
                retries = 0;
            }
        }
    }

    fn pump_one_buffer(&mut self, target_us: i64, sh: &SharedAudio) -> bool {
        let t0 = read_ticks();
        self.feed_input();
        let mut info = AMediaCodecBufferInfo::default();
        let out_idx = unsafe { (self.m_api.codec_dequeue_output_buffer)(self.codec, &mut info, 2_000) };

        if out_idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
            let of = unsafe { (self.m_api.codec_get_output_format)(self.codec) };
            if !of.is_null() {
                let mut nsr = self.codec_sr;
                let mut nch = self.codec_ch;
                unsafe {
                    let _ = (self.m_api.format_get_int32)(of, c"sample-rate".as_ptr(), &mut nsr);
                    let _ = (self.m_api.format_get_int32)(of, c"channel-count".as_ptr(), &mut nch);
                    let _ = (self.m_api.format_delete)(of);
                }
                self.codec_sr = nsr.clamp(8_000, 192_000);
                self.codec_ch = nch.clamp(1, 2);
            }
            return true;
        }
        if out_idx < 0 {
            return out_idx != AMEDIACODEC_INFO_TRY_AGAIN_LATER;
        }

        let pts = info.presentation_time_us;
        let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
        if eos { self.eos_out = true; }
        if info.size > 0 { self.last_pts_us = pts; }
        let skip_stale = pts + 80_000 < target_us;

        if !skip_stale && info.size > 0 {
            let mut cap = 0usize;
            let ptr = unsafe { (self.m_api.codec_get_output_buffer)(self.codec, out_idx as usize, &mut cap) };
            let off = info.offset.max(0) as usize;
            let bytes = (info.size as usize).min(cap.saturating_sub(off));
            if !ptr.is_null() && bytes >= 2 {
                let raw = unsafe { core::slice::from_raw_parts(ptr.add(off), bytes) };
                self.resample_and_push(raw, sh);
                let dt_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
                klog::record_stage_us("AUD_OUT", dt_us);
            }
        }
        unsafe { let _ = (self.m_api.codec_release_output_buffer)(self.codec, out_idx as usize, false); }
        true
    }

    fn xruns(&self) -> u32 {
        let hw = if !self.stream.is_null() {
            self.a_api.get_xrun_count.map(|f| unsafe { f(self.stream) }.max(0) as u32).unwrap_or(0)
        } else {
            0
        };
        hw + self.ring.cb_underruns.load(Ordering::Relaxed)
    }

    #[inline]
    fn vu_level(&self) -> f32 {
        f32::from_bits(self.ring.vu_level_bits.load(Ordering::Relaxed))
    }
}

impl Drop for ActiveAudio {
    fn drop(&mut self) {
        self.ring.playing.store(false, Ordering::Relaxed);
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.a_api.request_stop)(self.stream);
                let _ = (self.a_api.close_stream)(self.stream);
                self.stream = core::ptr::null_mut();
            }
            drop(Arc::from_raw(self.ring_raw));
            let _ = (self.m_api.codec_stop)(self.codec);
            let _ = (self.m_api.codec_delete)(self.codec);
            let _ = (self.m_api.extractor_delete)(self.extractor);
            libc::close(self.dup_fd);
        }
    }
}

pub struct AudioPlayer {
    shared: Arc<SharedAudio>,
    _worker: JoinHandle<()>,
}

impl AudioPlayer {
    pub fn spawn() -> Self {
        let shared = Arc::new(SharedAudio {
            pending_load: Mutex::new(None),
            pending_unload: AtomicBool::new(false),
            stats: Mutex::new(AudioStats::default()),
            source_time_bits: AtomicU32::new(0.0f32.to_bits()),
            gain_bits: AtomicU32::new(1.0f32.to_bits()),
            playing: AtomicBool::new(false),
            muted: AtomicBool::new(false),
            has_clip: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });

        let sh = Arc::clone(&shared);
        let worker = std::thread::spawn(move || {
            klog::set_thread_name("magma-aud");
            let _ = ve_hal::cpu::pin_little_cluster();
            klog::log(KLevel::Info, "AAUDIO", "Callback-SPSC AAudio worker ready");

            let mut active: Option<ActiveAudio> = None;

            while !sh.stop.load(Ordering::Relaxed) {
                if sh.pending_unload.swap(false, Ordering::AcqRel) {
                    drop(active.take());
                    if let Ok(mut st) = sh.stats.lock() { *st = AudioStats::default(); }
                }

                let next = sh.pending_load.lock().ok().and_then(|mut g| g.take());
                if let Some(load) = next {
                    drop(active.take());
                    match ActiveAudio::open(load) {
                        Ok(mut a) => {
                            let cur_us = (f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0) * 1_000_000.0) as i64;
                            a.seek_to(cur_us);
                            if let Ok(mut st) = sh.stats.lock() {
                                *st = AudioStats {
                                    active: true,
                                    sample_rate: a.stream_sr as u32,
                                    channels: a.stream_ch as u32,
                                    xruns: 0,
                                    playing: false,
                                    vu_level: 0.0,
                                };
                            }
                            active = Some(a);
                        }
                        Err(e) => {
                            klog::log(KLevel::Warn, "AAUDIO", &format!("Audio unavailable: {e}"));
                        }
                    }
                    continue;
                }

                let Some(aud) = active.as_mut() else {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    continue;
                };

                if aud.ring.disconnected.load(Ordering::Acquire) {
                    match aud.reopen_stream() {
                        Ok(()) => {
                            let cur_us = (f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0) * 1_000_000.0) as i64;
                            aud.seek_to(cur_us);
                            if let Ok(mut st) = sh.stats.lock() {
                                st.sample_rate = aud.stream_sr as u32;
                                st.channels = aud.stream_ch as u32;
                            }
                        }
                        Err(e) => {
                            klog::log(KLevel::Warn, "AAUDIO", &format!("Stream reopen retry ({e})"));
                            std::thread::sleep(std::time::Duration::from_millis(120));
                            continue;
                        }
                    }
                }

                let playing = sh.playing.load(Ordering::Relaxed);
                let has_clip = sh.has_clip.load(Ordering::Relaxed);
                let gain = f32::from_bits(sh.gain_bits.load(Ordering::Relaxed));
                let muted = sh.muted.load(Ordering::Relaxed);

                aud.ring.target_gain_bits.store(gain.to_bits(), Ordering::Relaxed);
                aud.ring.muted.store(muted, Ordering::Relaxed);

                if !playing || !has_clip {
                    aud.ring.playing.store(false, Ordering::Relaxed);
                    if let Ok(mut st) = sh.stats.lock() {
                        st.playing = false;
                        st.xruns = aud.xruns();
                        st.vu_level = 0.0;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }

                aud.ring.playing.store(true, Ordering::Relaxed);

                let src_sec = f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0);
                let target_us = ((src_sec * 1_000_000.0) as i64).min(aud.duration_us);
                let near_end = target_us >= aud.duration_us.saturating_sub(250_000);
                if aud.eos_out && near_end {
                    if aud.buffered_us() < 15_000 {
                        aud.ring.playing.store(false, Ordering::Relaxed);
                    }
                    if let Ok(mut st) = sh.stats.lock() {
                        st.vu_level = aud.vu_level();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }

                let speaker_pts_us = aud.last_pts_us.saturating_sub(aud.buffered_us());
                let drift = target_us - speaker_pts_us;
                let wrapped_after_eos = aud.eos_out && !near_end;
                if wrapped_after_eos || drift.abs() > 380_000 {
                    aud.seek_to(target_us);
                }

                if aud.buffered_us() >= 240_000 {
                    if let Ok(mut st) = sh.stats.lock() {
                        st.playing = true;
                        st.xruns = aud.xruns();
                        st.vu_level = aud.vu_level();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }

                let progressed = aud.pump_one_buffer(target_us, &sh);
                if let Ok(mut st) = sh.stats.lock() {
                    st.playing = true;
                    st.xruns = aud.xruns();
                    st.vu_level = aud.vu_level();
                }
                if !progressed {
                    std::thread::sleep(std::time::Duration::from_millis(3));
                }
            }
        });

        Self { shared, _worker: worker }
    }

    pub fn load_fd(&self, raw_fd: c_int, name: String) {
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        if unsafe { libc::fstat(raw_fd, &mut st) } != 0 { return; }
        let dup_fd = unsafe { libc::dup(raw_fd) };
        if dup_fd < 0 { return; }
        let item = PendingAudio { dup_fd, file_size: st.st_size as i64, name };
        if let Ok(mut g) = self.shared.pending_load.lock() {
            if let Some(old) = g.replace(item) { unsafe { libc::close(old.dup_fd) }; }
        }
    }

    pub fn unload(&self) {
        self.shared.pending_unload.store(true, Ordering::Release);
    }

    #[inline]
    pub fn sync_timeline(&self, source_sec: f32, playing: bool, has_clip: bool, gain: f32, muted: bool) {
        self.shared.source_time_bits.store(source_sec.max(0.0).to_bits(), Ordering::Relaxed);
        self.shared.gain_bits.store(gain.to_bits(), Ordering::Relaxed);
        self.shared.playing.store(playing, Ordering::Relaxed);
        self.shared.has_clip.store(has_clip, Ordering::Relaxed);
        self.shared.muted.store(muted, Ordering::Relaxed);
    }

    pub fn stats(&self) -> AudioStats {
        self.shared.stats.lock().map(|g| *g).unwrap_or_default()
    }
}
