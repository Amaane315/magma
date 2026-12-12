use crate::ndk_media::{
    AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM, AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED,
    AMEDIACODEC_INFO_TRY_AGAIN_LATER, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMediaCodecBufferInfo,
    MediaNdkApi, media_api,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;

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
    open_stream: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    request_start: unsafe extern "C" fn(*mut c_void) -> i32,
    request_pause: unsafe extern "C" fn(*mut c_void) -> i32,
    request_flush: unsafe extern "C" fn(*mut c_void) -> i32,
    request_stop: unsafe extern "C" fn(*mut c_void) -> i32,
    close_stream: unsafe extern "C" fn(*mut c_void) -> i32,
    write_stream: unsafe extern "C" fn(*mut c_void, *const c_void, i32, i64) -> i32,
    get_sample_rate: unsafe extern "C" fn(*mut c_void) -> i32,
    get_channel_count: unsafe extern "C" fn(*mut c_void) -> i32,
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
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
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
                open_stream: load_aa(lib, c"AAudioStreamBuilder_openStream")?,
                request_start: load_aa(lib, c"AAudioStream_requestStart")?,
                request_pause: load_aa(lib, c"AAudioStream_requestPause")?,
                request_flush: load_aa(lib, c"AAudioStream_requestFlush")?,
                request_stop: load_aa(lib, c"AAudioStream_requestStop")?,
                close_stream: load_aa(lib, c"AAudioStream_close")?,
                write_stream: load_aa(lib, c"AAudioStream_write")?,
                get_sample_rate: load_aa(lib, c"AAudioStream_getSampleRate")?,
                get_channel_count: load_aa(lib, c"AAudioStream_getChannelCount")?,
                get_xrun_count: load_aa_opt(lib, c"AAudioStream_getXRunCount"),
            })
        })();
        if loaded.is_err() {
            libc::dlclose(lib);
        }
        loaded
    });
    res.as_ref().map_err(|e| *e)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStats {
    pub active: bool,
    pub sample_rate: u32,
    pub channels: u32,
    pub xruns: u32,
    pub playing: bool,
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
    sample_rate: i32,
    channels: i32,
    duration_us: i64,
    last_pts_us: i64,
    eos_in: bool,
    eos_out: bool,
    stream_started: bool,
    pcm_scratch: Vec<i16>,
}

impl ActiveAudio {
    fn open_aaudio_stream(a_api: &'static AAudioApi, sr: i32, ch: i32) -> Result<*mut c_void, String> {
        let mut builder: *mut c_void = core::ptr::null_mut();
        let st = unsafe { (a_api.create_builder)(&mut builder) };
        if st != 0 || builder.is_null() {
            return Err(format!("AAudio_createStreamBuilder err={st}"));
        }
        unsafe {
            (a_api.set_direction)(builder, AAUDIO_DIRECTION_OUTPUT);
            (a_api.set_sharing_mode)(builder, AAUDIO_SHARING_MODE_SHARED);
            (a_api.set_sample_rate)(builder, sr);
            (a_api.set_channel_count)(builder, ch);
            (a_api.set_format)(builder, AAUDIO_FORMAT_PCM_I16);
            (a_api.set_perf_mode)(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        }
        let mut stream: *mut c_void = core::ptr::null_mut();
        let ost = unsafe { (a_api.open_stream)(builder, &mut stream) };
        unsafe {
            let _ = (a_api.delete_builder)(builder);
        }
        if ost != 0 || stream.is_null() {
            return Err(format!("AAudioStreamBuilder_openStream err={ost}"));
        }
        Ok(stream)
    }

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
            if fmt.is_null() {
                continue;
            }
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
        let c_st = unsafe {
            (m_api.codec_configure)(codec, chosen_fmt, core::ptr::null_mut(), core::ptr::null_mut(), 0)
        };
        unsafe { (m_api.format_delete)(chosen_fmt) };
        if c_st != 0 || unsafe { (m_api.codec_start)(codec) } != 0 {
            unsafe {
                (m_api.codec_delete)(codec);
                (m_api.extractor_delete)(extractor);
                libc::close(load.dup_fd);
            }
            return Err(format!("audio codec configure/start err={c_st}"));
        }

        let stream = match Self::open_aaudio_stream(a_api, sr, ch) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    let _ = (m_api.codec_stop)(codec);
                    let _ = (m_api.codec_delete)(codec);
                    let _ = (m_api.extractor_delete)(extractor);
                    libc::close(load.dup_fd);
                }
                return Err(e);
            }
        };

        let act_sr = unsafe { (a_api.get_sample_rate)(stream) }.max(sr);
        let act_ch = unsafe { (a_api.get_channel_count)(stream) }.max(ch);
        klog::log(
            KLevel::Info,
            "AAUDIO",
            &format!(
                "ACTIVE '{}' | {} {}Hz {}ch LowLatency PCM_I16 (dur={:.2}s)",
                load.name,
                chosen_mime,
                act_sr,
                act_ch,
                dur_us as f64 / 1e6
            ),
        );

        Ok(Self {
            m_api,
            a_api,
            dup_fd: load.dup_fd,
            extractor,
            codec,
            stream,
            sample_rate: act_sr,
            channels: act_ch,
            duration_us: dur_us.max(100_000),
            last_pts_us: -1_000_000,
            eos_in: false,
            eos_out: false,
            stream_started: false,
            pcm_scratch: Vec::with_capacity(8192),
        })
    }

    fn ensure_started(&mut self) {
        if !self.stream_started {
            unsafe {
                let _ = (self.a_api.request_start)(self.stream);
            }
            self.stream_started = true;
        }
    }

    fn ensure_paused(&mut self) {
        if self.stream_started {
            unsafe {
                let _ = (self.a_api.request_pause)(self.stream);
                let _ = (self.a_api.request_flush)(self.stream);
            }
            self.stream_started = false;
        }
    }

    fn seek_to(&mut self, target_us: i64) {
        let clamped = target_us.clamp(0, self.duration_us);
        unsafe {
            let _ = (self.m_api.codec_flush)(self.codec);
            let _ = (self.m_api.extractor_seek_to)(
                self.extractor,
                clamped,
                AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC,
            );
            if self.stream_started {
                let _ = (self.a_api.request_pause)(self.stream);
                let _ = (self.a_api.request_flush)(self.stream);
                let _ = (self.a_api.request_start)(self.stream);
            }
        }
        self.eos_in = false;
        self.eos_out = false;
        self.last_pts_us = clamped;
    }

    fn feed_input(&mut self) {
        for _ in 0..4 {
            if self.eos_in {
                break;
            }
            let idx = unsafe { (self.m_api.codec_dequeue_input_buffer)(self.codec, 0) };
            if idx < 0 {
                break;
            }
            let mut cap = 0usize;
            let ptr = unsafe { (self.m_api.codec_get_input_buffer)(self.codec, idx as usize, &mut cap) };
            if ptr.is_null() || cap == 0 {
                break;
            }
            let sz = unsafe { (self.m_api.extractor_read_sample_data)(self.extractor, ptr, cap) };
            if sz < 0 {
                self.eos_in = true;
                unsafe {
                    let _ = (self.m_api.codec_queue_input_buffer)(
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
            let pts = unsafe { (self.m_api.extractor_get_sample_time)(self.extractor) }.max(0) as u64;
            unsafe {
                let _ = (self.m_api.codec_queue_input_buffer)(
                    self.codec,
                    idx as usize,
                    0,
                    sz as usize,
                    pts,
                    0,
                );
                let _ = (self.m_api.extractor_advance)(self.extractor);
            }
        }
    }

    fn pump_one_buffer(&mut self, target_us: i64, gain: f32, muted: bool) -> bool {
        let t0 = read_ticks();
        self.feed_input();
        let mut info = AMediaCodecBufferInfo::default();
        let out_idx = unsafe { (self.m_api.codec_dequeue_output_buffer)(self.codec, &mut info, 4_000) };

        if out_idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED {
            let of = unsafe { (self.m_api.codec_get_output_format)(self.codec) };
            if !of.is_null() {
                let mut nsr = self.sample_rate;
                let mut nch = self.channels;
                unsafe {
                    let _ = (self.m_api.format_get_int32)(of, c"sample-rate".as_ptr(), &mut nsr);
                    let _ = (self.m_api.format_get_int32)(of, c"channel-count".as_ptr(), &mut nch);
                    let _ = (self.m_api.format_delete)(of);
                }
                nch = nch.clamp(1, 2);
                if nsr > 0 && (nsr != self.sample_rate || nch != self.channels) {
                    if let Ok(new_stream) = Self::open_aaudio_stream(self.a_api, nsr, nch) {
                        unsafe {
                            let _ = (self.a_api.request_stop)(self.stream);
                            let _ = (self.a_api.close_stream)(self.stream);
                        }
                        self.stream = new_stream;
                        self.sample_rate = nsr;
                        self.channels = nch;
                        self.stream_started = false;
                        self.ensure_started();
                    }
                }
            }
            return true;
        }

        if out_idx < 0 {
            return out_idx != AMEDIACODEC_INFO_TRY_AGAIN_LATER;
        }

        let pts = info.presentation_time_us;
        let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
        if eos {
            self.eos_out = true;
        }
        if info.size > 0 {
            self.last_pts_us = pts;
        }
        let skip_stale = pts + 60_000 < target_us;

        if !skip_stale && info.size > 0 {
            let mut cap = 0usize;
            let ptr = unsafe { (self.m_api.codec_get_output_buffer)(self.codec, out_idx as usize, &mut cap) };
            let off = info.offset.max(0) as usize;
            let bytes = (info.size as usize).min(cap.saturating_sub(off));
            let sample_count = bytes / 2;
            let ch = self.channels.max(1) as usize;
            let frame_count = (sample_count / ch) as i32;

            if !ptr.is_null() && frame_count > 0 {
                self.ensure_started();
                let raw = unsafe { core::slice::from_raw_parts(ptr.add(off), sample_count * 2) };
                self.pcm_scratch.clear();
                self.pcm_scratch.reserve(sample_count);
                let g = if muted { 0.0 } else { gain.clamp(0.0, 2.0) };
                for pair in raw.chunks_exact(2) {
                    let s = i16::from_le_bytes([pair[0], pair[1]]) as f32;
                    let scaled = (s * g).clamp(-32768.0, 32767.0) as i16;
                    self.pcm_scratch.push(scaled);
                }
                let wres = unsafe {
                    (self.a_api.write_stream)(
                        self.stream,
                        self.pcm_scratch.as_ptr() as *const c_void,
                        frame_count,
                        40_000_000,
                    )
                };
                if wres < 0 {
                    klog::log(KLevel::Warn, "AAUDIO", &format!("AAudioStream_write err={wres}"));
                }
                let dt_us = ticks_to_ns(read_ticks().saturating_sub(t0)) / 1_000;
                klog::record_stage_us("AUD_OUT", dt_us);
            }
        }

        unsafe {
            let _ = (self.m_api.codec_release_output_buffer)(self.codec, out_idx as usize, false);
        }
        true
    }

    fn xruns(&self) -> u32 {
        self.a_api
            .get_xrun_count
            .map(|f| unsafe { f(self.stream) }.max(0) as u32)
            .unwrap_or(0)
    }
}

impl Drop for ActiveAudio {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.a_api.request_stop)(self.stream);
            let _ = (self.a_api.close_stream)(self.stream);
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
            klog::log(KLevel::Info, "AAUDIO", "Low-latency AAudio worker ready");

            let mut active: Option<ActiveAudio> = None;

            while !sh.stop.load(Ordering::Relaxed) {
                if sh.pending_unload.swap(false, Ordering::AcqRel) {
                    drop(active.take());
                    if let Ok(mut st) = sh.stats.lock() {
                        *st = AudioStats::default();
                    }
                }

                let next = sh.pending_load.lock().ok().and_then(|mut g| g.take());
                if let Some(load) = next {
                    drop(active.take());
                    match ActiveAudio::open(load) {
                        Ok(mut a) => {
                            let cur_us = (f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0)
                                * 1_000_000.0) as i64;
                            a.seek_to(cur_us);
                            if let Ok(mut st) = sh.stats.lock() {
                                *st = AudioStats {
                                    active: true,
                                    sample_rate: a.sample_rate as u32,
                                    channels: a.channels as u32,
                                    xruns: 0,
                                    playing: false,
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

                let playing = sh.playing.load(Ordering::Relaxed);
                let has_clip = sh.has_clip.load(Ordering::Relaxed);
                if !playing || !has_clip {
                    aud.ensure_paused();
                    if let Ok(mut st) = sh.stats.lock() {
                        st.playing = false;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }

                let src_sec = f32::from_bits(sh.source_time_bits.load(Ordering::Relaxed)).max(0.0);
                let target_us = ((src_sec * 1_000_000.0) as i64).min(aud.duration_us);
                let near_end = target_us >= aud.duration_us.saturating_sub(250_000);
                if aud.eos_out && near_end {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }
                let drift = target_us - aud.last_pts_us;
                let wrapped_after_eos = aud.eos_out && !near_end;
                if wrapped_after_eos || drift.abs() > 260_000 {
                    aud.seek_to(target_us);
                }

                let gain = f32::from_bits(sh.gain_bits.load(Ordering::Relaxed));
                let muted = sh.muted.load(Ordering::Relaxed);

                // Don't race far ahead of timeline clock
                if aud.last_pts_us > target_us + 80_000 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }

                let progressed = aud.pump_one_buffer(target_us, gain, muted);
                if let Ok(mut st) = sh.stats.lock() {
                    st.playing = true;
                    st.xruns = aud.xruns();
                }
                if !progressed {
                    std::thread::sleep(std::time::Duration::from_millis(3));
                }
            }
        });

        Self {
            shared,
            _worker: worker,
        }
    }

    pub fn load_fd(&self, raw_fd: c_int, name: String) {
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        if unsafe { libc::fstat(raw_fd, &mut st) } != 0 {
            return;
        }
        let dup_fd = unsafe { libc::dup(raw_fd) };
        if dup_fd < 0 {
            return;
        }
        let item = PendingAudio {
            dup_fd,
            file_size: st.st_size as i64,
            name,
        };
        if let Ok(mut g) = self.shared.pending_load.lock() {
            if let Some(old) = g.replace(item) {
                unsafe { libc::close(old.dup_fd) };
            }
        }
    }

    pub fn unload(&self) {
        self.shared.pending_unload.store(true, Ordering::Release);
    }

    #[inline]
    pub fn sync_timeline(&self, source_sec: f32, playing: bool, has_clip: bool, gain: f32, muted: bool) {
        self.shared
            .source_time_bits
            .store(source_sec.max(0.0).to_bits(), Ordering::Relaxed);
        self.shared.gain_bits.store(gain.to_bits(), Ordering::Relaxed);
        self.shared.playing.store(playing, Ordering::Relaxed);
        self.shared.has_clip.store(has_clip, Ordering::Relaxed);
        self.shared.muted.store(muted, Ordering::Relaxed);
    }

    pub fn stats(&self) -> AudioStats {
        self.shared.stats.lock().map(|g| *g).unwrap_or_default()
    }
}
