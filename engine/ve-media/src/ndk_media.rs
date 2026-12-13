use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

pub const AIMAGE_FORMAT_PRIVATE: i32 = 0x22;
pub const AIMAGE_FORMAT_YUV_420_888: i32 = 0x23;
pub const AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN: u64 = 3u64;
pub const AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE: u64 = 1u64 << 8;

pub const AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC: u32 = 0;
pub const AMEDIACODEC_CONFIGURE_FLAG_ENCODE: u32 = 1;
pub const AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG: u32 = 2;
pub const AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM: u32 = 4;
pub const AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED: isize = -3;
pub const AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED: isize = -2;
pub const AMEDIACODEC_INFO_TRY_AGAIN_LATER: isize = -1;

pub const COLOR_FORMAT_YUV420_PLANAR: i32 = 19;
pub const COLOR_FORMAT_YUV420_SEMIPLANAR: i32 = 21;
pub const COLOR_FORMAT_SURFACE: i32 = 0x7F00_0789; // 2130708361 (MediaCodec Surface input)

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AMediaCodecBufferInfo {
    pub offset: i32,
    pub size: i32,
    pub presentation_time_us: i64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AHardwareBufferDesc {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub format: u32,
    pub usage: u64,
    pub stride: u32,
    pub rfu0: u32,
    pub rfu1: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AImageCropRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

pub struct MediaNdkApi {
    _lib_media: *mut c_void,
    _lib_android: *mut c_void,

    pub extractor_new: unsafe extern "C" fn() -> *mut c_void,
    pub extractor_delete: unsafe extern "C" fn(*mut c_void) -> i32,
    pub extractor_set_data_source_fd: unsafe extern "C" fn(*mut c_void, c_int, i64, i64) -> i32,
    pub extractor_get_track_count: unsafe extern "C" fn(*mut c_void) -> usize,
    pub extractor_get_track_format: unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void,
    pub extractor_select_track: unsafe extern "C" fn(*mut c_void, usize) -> i32,
    pub extractor_seek_to: unsafe extern "C" fn(*mut c_void, i64, u32) -> i32,
    pub extractor_read_sample_data: unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> isize,
    pub extractor_get_sample_time: unsafe extern "C" fn(*mut c_void) -> i64,
    pub extractor_advance: unsafe extern "C" fn(*mut c_void) -> bool,

    pub format_new: unsafe extern "C" fn() -> *mut c_void,
    pub format_delete: unsafe extern "C" fn(*mut c_void) -> i32,
    pub format_set_string: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char),
    pub format_set_int32: unsafe extern "C" fn(*mut c_void, *const c_char, i32),
    pub format_get_string: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *const c_char) -> bool,
    pub format_get_int32: unsafe extern "C" fn(*mut c_void, *const c_char, *mut i32) -> bool,
    pub format_get_int64: unsafe extern "C" fn(*mut c_void, *const c_char, *mut i64) -> bool,

    pub codec_create_decoder_by_type: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    pub codec_create_encoder_by_type: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    pub codec_create_by_name: Option<unsafe extern "C" fn(*const c_char) -> *mut c_void>,
    pub codec_configure: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, u32) -> i32,
    pub codec_create_input_surface: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>,
    pub codec_signal_end_of_input_stream: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub codec_start: unsafe extern "C" fn(*mut c_void) -> i32,
    pub codec_stop: unsafe extern "C" fn(*mut c_void) -> i32,
    pub codec_flush: unsafe extern "C" fn(*mut c_void) -> i32,
    pub codec_set_parameters: Option<unsafe extern "C" fn(*mut c_void, *const c_void) -> i32>,
    pub codec_delete: unsafe extern "C" fn(*mut c_void) -> i32,
    pub codec_get_input_format: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub codec_get_output_format: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    pub codec_dequeue_input_buffer: unsafe extern "C" fn(*mut c_void, i64) -> isize,
    pub codec_get_input_buffer: unsafe extern "C" fn(*mut c_void, usize, *mut usize) -> *mut u8,
    pub codec_queue_input_buffer: unsafe extern "C" fn(*mut c_void, usize, i64, usize, u64, u32) -> i32,
    pub codec_dequeue_output_buffer: unsafe extern "C" fn(*mut c_void, *mut AMediaCodecBufferInfo, i64) -> isize,
    pub codec_get_output_buffer: unsafe extern "C" fn(*mut c_void, usize, *mut usize) -> *mut u8,
    pub codec_release_output_buffer: unsafe extern "C" fn(*mut c_void, usize, bool) -> i32,

    pub muxer_new: unsafe extern "C" fn(c_int, c_int) -> *mut c_void,
    pub muxer_add_track: unsafe extern "C" fn(*mut c_void, *const c_void) -> isize,
    pub muxer_set_orientation_hint: Option<unsafe extern "C" fn(*mut c_void, i32) -> i32>,
    pub muxer_start: unsafe extern "C" fn(*mut c_void) -> i32,
    pub muxer_write_sample_data: unsafe extern "C" fn(*mut c_void, usize, *const u8, *const AMediaCodecBufferInfo) -> i32,
    pub muxer_stop: unsafe extern "C" fn(*mut c_void) -> i32,
    pub muxer_delete: unsafe extern "C" fn(*mut c_void) -> i32,

    pub image_reader_new_with_usage: unsafe extern "C" fn(i32, i32, i32, u64, i32, *mut *mut c_void) -> i32,
    pub image_reader_delete: unsafe extern "C" fn(*mut c_void),
    pub image_reader_get_window: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub image_reader_acquire_latest_image: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub image_reader_acquire_next_image: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    pub image_delete: unsafe extern "C" fn(*mut c_void),
    pub image_get_hardware_buffer: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32,
    pub image_get_plane_data: unsafe extern "C" fn(*const c_void, c_int, *mut *mut u8, *mut c_int) -> i32,
    pub image_get_plane_row_stride: unsafe extern "C" fn(*const c_void, c_int, *mut c_int) -> i32,
    pub image_get_plane_pixel_stride: unsafe extern "C" fn(*const c_void, c_int, *mut c_int) -> i32,
    pub image_get_crop_rect: Option<unsafe extern "C" fn(*const c_void, *mut AImageCropRect) -> i32>,
    pub image_get_width: unsafe extern "C" fn(*const c_void, *mut i32) -> i32,
    pub image_get_height: unsafe extern "C" fn(*const c_void, *mut i32) -> i32,

    pub ahb_describe: unsafe extern "C" fn(*const c_void, *mut AHardwareBufferDesc),
    pub ahb_get_id: Option<unsafe extern "C" fn(*const c_void, *mut u64) -> i32>,
    pub native_window_release: Option<unsafe extern "C" fn(*mut c_void)>,
}

unsafe impl Send for MediaNdkApi {}
unsafe impl Sync for MediaNdkApi {}

static API: OnceLock<Result<MediaNdkApi, &'static str>> = OnceLock::new();

unsafe fn load_sym<T>(lib: *mut c_void, name: &CStr) -> Result<T, &'static str> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        return Err("dlsym_missing_media_symbol");
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

unsafe fn load_opt_sym<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
}

pub fn media_api() -> Result<&'static MediaNdkApi, &'static str> {
    let res = API.get_or_init(|| unsafe {
        let lib_media = libc::dlopen(c"libmediandk.so".as_ptr(), libc::RTLD_NOW);
        if lib_media.is_null() {
            return Err("dlopen_libmediandk_failed");
        }
        let lib_android = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW);
        if lib_android.is_null() {
            libc::dlclose(lib_media);
            return Err("dlopen_libandroid_failed");
        }

        let loaded = (|| -> Result<MediaNdkApi, &'static str> {
            Ok(MediaNdkApi {
                _lib_media: lib_media,
                _lib_android: lib_android,
                extractor_new: load_sym(lib_media, c"AMediaExtractor_new")?,
                extractor_delete: load_sym(lib_media, c"AMediaExtractor_delete")?,
                extractor_set_data_source_fd: load_sym(lib_media, c"AMediaExtractor_setDataSourceFd")?,
                extractor_get_track_count: load_sym(lib_media, c"AMediaExtractor_getTrackCount")?,
                extractor_get_track_format: load_sym(lib_media, c"AMediaExtractor_getTrackFormat")?,
                extractor_select_track: load_sym(lib_media, c"AMediaExtractor_selectTrack")?,
                extractor_seek_to: load_sym(lib_media, c"AMediaExtractor_seekTo")?,
                extractor_read_sample_data: load_sym(lib_media, c"AMediaExtractor_readSampleData")?,
                extractor_get_sample_time: load_sym(lib_media, c"AMediaExtractor_getSampleTime")?,
                extractor_advance: load_sym(lib_media, c"AMediaExtractor_advance")?,

                format_new: load_sym(lib_media, c"AMediaFormat_new")?,
                format_delete: load_sym(lib_media, c"AMediaFormat_delete")?,
                format_set_string: load_sym(lib_media, c"AMediaFormat_setString")?,
                format_set_int32: load_sym(lib_media, c"AMediaFormat_setInt32")?,
                format_get_string: load_sym(lib_media, c"AMediaFormat_getString")?,
                format_get_int32: load_sym(lib_media, c"AMediaFormat_getInt32")?,
                format_get_int64: load_sym(lib_media, c"AMediaFormat_getInt64")?,

                codec_create_decoder_by_type: load_sym(lib_media, c"AMediaCodec_createDecoderByType")?,
                codec_create_encoder_by_type: load_sym(lib_media, c"AMediaCodec_createEncoderByType")?,
                codec_create_by_name: load_opt_sym(lib_media, c"AMediaCodec_createCodecByName"),
                codec_configure: load_sym(lib_media, c"AMediaCodec_configure")?,
                codec_create_input_surface: load_opt_sym(lib_media, c"AMediaCodec_createInputSurface"),
                codec_signal_end_of_input_stream: load_opt_sym(lib_media, c"AMediaCodec_signalEndOfInputStream"),
                codec_start: load_sym(lib_media, c"AMediaCodec_start")?,
                codec_stop: load_sym(lib_media, c"AMediaCodec_stop")?,
                codec_flush: load_sym(lib_media, c"AMediaCodec_flush")?,
                codec_set_parameters: load_opt_sym(lib_media, c"AMediaCodec_setParameters"),
                codec_delete: load_sym(lib_media, c"AMediaCodec_delete")?,
                codec_get_input_format: load_opt_sym(lib_media, c"AMediaCodec_getInputFormat"),
                codec_get_output_format: load_sym(lib_media, c"AMediaCodec_getOutputFormat")?,
                codec_dequeue_input_buffer: load_sym(lib_media, c"AMediaCodec_dequeueInputBuffer")?,
                codec_get_input_buffer: load_sym(lib_media, c"AMediaCodec_getInputBuffer")?,
                codec_queue_input_buffer: load_sym(lib_media, c"AMediaCodec_queueInputBuffer")?,
                codec_dequeue_output_buffer: load_sym(lib_media, c"AMediaCodec_dequeueOutputBuffer")?,
                codec_get_output_buffer: load_sym(lib_media, c"AMediaCodec_getOutputBuffer")?,
                codec_release_output_buffer: load_sym(lib_media, c"AMediaCodec_releaseOutputBuffer")?,

                muxer_new: load_sym(lib_media, c"AMediaMuxer_new")?,
                muxer_add_track: load_sym(lib_media, c"AMediaMuxer_addTrack")?,
                muxer_set_orientation_hint: load_opt_sym(lib_media, c"AMediaMuxer_setOrientationHint"),
                muxer_start: load_sym(lib_media, c"AMediaMuxer_start")?,
                muxer_write_sample_data: load_sym(lib_media, c"AMediaMuxer_writeSampleData")?,
                muxer_stop: load_sym(lib_media, c"AMediaMuxer_stop")?,
                muxer_delete: load_sym(lib_media, c"AMediaMuxer_delete")?,

                image_reader_new_with_usage: load_sym(lib_media, c"AImageReader_newWithUsage")?,
                image_reader_delete: load_sym(lib_media, c"AImageReader_delete")?,
                image_reader_get_window: load_sym(lib_media, c"AImageReader_getWindow")?,
                image_reader_acquire_latest_image: load_sym(lib_media, c"AImageReader_acquireLatestImage")?,
                image_reader_acquire_next_image: load_sym(lib_media, c"AImageReader_acquireNextImage")?,
                image_delete: load_sym(lib_media, c"AImage_delete")?,
                image_get_hardware_buffer: load_sym(lib_media, c"AImage_getHardwareBuffer")?,
                image_get_plane_data: load_sym(lib_media, c"AImage_getPlaneData")?,
                image_get_plane_row_stride: load_sym(lib_media, c"AImage_getPlaneRowStride")?,
                image_get_plane_pixel_stride: load_sym(lib_media, c"AImage_getPlanePixelStride")?,
                image_get_crop_rect: load_opt_sym(lib_media, c"AImage_getCropRect"),
                image_get_width: load_sym(lib_media, c"AImage_getWidth")?,
                image_get_height: load_sym(lib_media, c"AImage_getHeight")?,

                ahb_describe: load_sym(lib_android, c"AHardwareBuffer_describe")?,
                ahb_get_id: load_opt_sym(lib_android, c"AHardwareBuffer_getId"),
                native_window_release: load_opt_sym(lib_android, c"ANativeWindow_release"),
            })
        })();

        if loaded.is_err() {
            libc::dlclose(lib_media);
            libc::dlclose(lib_android);
        }
        loaded
    });
    res.as_ref().map_err(|e| *e)
}
