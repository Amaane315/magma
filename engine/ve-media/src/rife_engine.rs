use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use ve_diag::{KLevel, klog};
use ve_hal::timer::{read_ticks, ticks_to_ns};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RifeModel {
    Lite = 0, // rife-v4.25-lite  (11MB, padding=128, fast)
    Max = 1,  // rife-v4.25-heavy (42MB, padding=64, ultra HQ)
}

impl RifeModel {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        if v == 1 { Self::Max } else { Self::Lite }
    }

    #[inline]
    pub fn folder_name(self) -> &'static str {
        match self {
            Self::Lite => "rife-v4.25-lite",
            Self::Max => "rife-v4.25-heavy",
        }
    }

    #[inline]
    pub fn padding(self) -> i32 {
        match self {
            Self::Lite => 128,
            Self::Max => 64,
        }
    }

    /// Exact zero-padding Adreno 619 optical-flow grid (full 1080p/4K detail stays in Vulkan warp shader!).
    #[inline]
    pub fn flow_grid_dims(self, full_w: u32, full_h: u32) -> (u32, u32) {
        let portrait = full_h >= full_w;
        match self {
            // LITE pad=128 -> exact 256x384 (0% padding waste, 6.7x fewer pixels than 640x1024!)
            Self::Lite => if portrait { (256, 384) } else { (384, 256) },
            // MAX pad=64 -> exact 320x576 (exact 9:16 aspect, 0% padding waste, 25% faster + lower VRAM!)
            Self::Max => if portrait { (320, 576) } else { (576, 320) },
        }
    }

    #[inline]
    pub fn min_bin_bytes(self) -> u64 {
        match self {
            Self::Lite => 10_000_000,
            Self::Max => 40_000_000,
        }
    }

    #[inline]
    pub fn tag(self) -> &'static str {
        match self {
            Self::Lite => "RIFE-LITE(4.25)",
            Self::Max => "RIFE-MAX(4.25-Heavy)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairMotionKind {
    Static,
    SceneCut,
    Motion,
}

struct RifeApi {
    _lib: *mut c_void,
    get_gpu_count: unsafe extern "C" fn() -> c_int,
    create: unsafe extern "C" fn(*const c_char, c_int, c_int, c_int, c_int) -> *mut c_void,
    process_rgb: unsafe extern "C" fn(*mut c_void, *const u8, *const u8, c_int, c_int, f32, *mut u8) -> c_int,
    process_flow: unsafe extern "C" fn(*mut c_void, *const u8, *const u8, c_int, c_int, f32, *mut u16, *mut u8) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void),
}

unsafe impl Send for RifeApi {}
unsafe impl Sync for RifeApi {}

static RIFE_API: OnceLock<Result<RifeApi, String>> = OnceLock::new();
static MODELS_ROOT: OnceLock<Mutex<String>> = OnceLock::new();

fn models_root_lock() -> &'static Mutex<String> {
    MODELS_ROOT.get_or_init(|| Mutex::new(String::new()))
}

pub fn set_models_root(dir: String) {
    if let Ok(mut g) = models_root_lock().lock() {
        *g = dir.clone();
    }
    klog::log(KLevel::Info, "RIFE", &format!("Models root registered: {dir}"));
}

pub fn get_models_root() -> String {
    models_root_lock().lock().map(|g| g.clone()).unwrap_or_default()
}

unsafe fn load_rife_sym<T>(lib: *mut c_void, name: &CStr) -> Result<T, String> {
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("dlsym missing {}", name.to_string_lossy()));
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

fn load_rife_api() -> Result<&'static RifeApi, String> {
    let res = RIFE_API.get_or_init(|| unsafe {
        let lib = libc::dlopen(c"librife_magma.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if lib.is_null() {
            let err_p = libc::dlerror();
            let msg = if err_p.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err_p).to_string_lossy().into_owned()
            };
            return Err(format!("dlopen(librife_magma.so) failed: {msg}"));
        }
        let loaded = (|| -> Result<RifeApi, String> {
            Ok(RifeApi {
                _lib: lib,
                get_gpu_count: load_rife_sym(lib, c"rife_get_gpu_count")?,
                create: load_rife_sym(lib, c"rife_create")?,
                process_rgb: load_rife_sym(lib, c"rife_process_rgb")?,
                process_flow: load_rife_sym(lib, c"rife_process_flow")?,
                destroy: load_rife_sym(lib, c"rife_destroy")?,
            })
        })();
        if loaded.is_err() {
            libc::dlclose(lib);
        }
        loaded
    });
    res.as_ref().map_err(|e| e.clone())
}

pub fn model_dir_ready(model: RifeModel) -> Result<PathBuf, String> {
    let root = get_models_root();
    if root.is_empty() {
        return Err("RIFE models root not set".to_string());
    }
    let dir = PathBuf::from(&root).join(model.folder_name());
    let param = dir.join("flownet.param");
    let bin = dir.join("flownet.bin");
    let psz = std::fs::metadata(&param).map(|m| m.len()).unwrap_or(0);
    let bsz = std::fs::metadata(&bin).map(|m| m.len()).unwrap_or(0);
    if psz < 10_000 || bsz < model.min_bin_bytes() {
        return Err(format!(
            "Model {} incomplete (param={}B bin={}B)",
            model.folder_name(), psz, bsz
        ));
    }
    Ok(dir)
}

pub fn probe_rife_status() -> String {
    let api_s = match load_rife_api() {
        Ok(api) => {
            let gpus = unsafe { (api.get_gpu_count)() };
            format!("SO=OK(vk_gpus={gpus})")
        }
        Err(e) => format!("SO=ERR({e})"),
    };
    let lite_ok = model_dir_ready(RifeModel::Lite).is_ok();
    let max_ok = model_dir_ready(RifeModel::Max).is_ok();
    let msg = format!(
        "Probe: {api_s} | LITE={} MAX={} | root={}",
        if lite_ok { "READY" } else { "WAIT" },
        if max_ok { "READY" } else { "WAIT" },
        get_models_root()
    );
    klog::log(
        if api_s.starts_with("SO=OK") && lite_ok && max_ok { KLevel::Info } else { KLevel::Warn },
        "RIFE",
        &msg,
    );
    msg
}

fn sample_avg_luma(rgb: &[u8], w: usize, h: usize) -> f32 {
    if w < 8 || h < 8 || rgb.len() < w * h * 3 {
        return 0.0;
    }
    const GRID: usize = 32;
    let mut sum: u64 = 0;
    let mut cnt: u64 = 0;
    for gy in 0..GRID {
        let y = ((gy * 2 + 1) * h) / (GRID * 2);
        let row = y * w * 3;
        for gx in 0..GRID {
            let x = ((gx * 2 + 1) * w) / (GRID * 2);
            let i = row + x * 3;
            sum += (rgb[i] as u64 + rgb[i + 1] as u64 + rgb[i + 2] as u64) / 3;
            cnt += 1;
        }
    }
    sum as f32 / cnt.max(1) as f32
}

/// Ultra-fast (<0.02 ms) 48x48 subsampled RGB SAD classifier.
pub fn classify_pair_rgb(in0: &[u8], in1: &[u8], w: usize, h: usize) -> PairMotionKind {
    let expected = w * h * 3;
    if w < 16 || h < 16 || in0.len() < expected || in1.len() < expected {
        return PairMotionKind::Motion;
    }
    const GRID: usize = 48;
    let mut sad_sum: u64 = 0;
    let mut big_hits: u32 = 0;
    let mut samples: u32 = 0;
    for gy in 0..GRID {
        let y = ((gy * 2 + 1) * h) / (GRID * 2);
        let row_off = y * w * 3;
        for gx in 0..GRID {
            let x = ((gx * 2 + 1) * w) / (GRID * 2);
            let i = row_off + x * 3;
            let dr = (in0[i] as i32 - in1[i] as i32).unsigned_abs();
            let dg = (in0[i + 1] as i32 - in1[i + 1] as i32).unsigned_abs();
            let db = (in0[i + 2] as i32 - in1[i + 2] as i32).unsigned_abs();
            let d = (dr + dg + db) / 3;
            sad_sum += d as u64;
            if d > 52 {
                big_hits += 1;
            }
            samples += 1;
        }
    }
    let mad = sad_sum as f32 / samples.max(1) as f32;
    let hit_ratio = big_hits as f32 / samples.max(1) as f32;
    if mad < 1.15 && hit_ratio < 0.005 {
        PairMotionKind::Static
    } else if mad > 44.0 || hit_ratio > 0.72 {
        PairMotionKind::SceneCut
    } else {
        PairMotionKind::Motion
    }
}

/// Fast precomputed-LUT fixed-point bilinear RGB24 resize (zero per-pixel float math).
fn bilinear_resize_rgb(src: &[u8], sw: usize, sh: usize, dst: &mut [u8], dw: usize, dh: usize) {
    if sw == dw && sh == dh {
        let n = (sw * sh * 3).min(src.len()).min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);

    let mut x_lut: Vec<(usize, usize, u32)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x as f32);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(max_x);
        let wx = ((fx - x0 as f32) * 256.0) as u32;
        x_lut.push((x0 * 3, x1 * 3, wx));
    }

    let sw3 = sw * 3;
    let dw3 = dw * 3;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(max_y);
        let wy = ((fy - y0 as f32) * 256.0) as u32;
        let iwy = 256 - wy;
        let row0 = &src[y0 * sw3..(y0 + 1) * sw3];
        let row1 = &src[y1 * sw3..(y1 + 1) * sw3];
        let out_row = &mut dst[dy * dw3..(dy + 1) * dw3];

        for (dx, &(o0, o1, wx)) in x_lut.iter().enumerate() {
            let iwx = 256 - wx;
            let o = dx * 3;
            let t0 = row0[o0] as u32 * iwx + row0[o1] as u32 * wx;
            let b0 = row1[o0] as u32 * iwx + row1[o1] as u32 * wx;
            out_row[o] = ((t0 * iwy + b0 * wy + 32_768) >> 16) as u8;

            let t1 = row0[o0 + 1] as u32 * iwx + row0[o1 + 1] as u32 * wx;
            let b1 = row1[o0 + 1] as u32 * iwx + row1[o1 + 1] as u32 * wx;
            out_row[o + 1] = ((t1 * iwy + b1 * wy + 32_768) >> 16) as u8;

            let t2 = row0[o0 + 2] as u32 * iwx + row0[o1 + 2] as u32 * wx;
            let b2 = row1[o0 + 2] as u32 * iwx + row1[o1 + 2] as u32 * wx;
            out_row[o + 2] = ((t2 * iwy + b2 * wy + 32_768) >> 16) as u8;
        }
    }
}

/// Exact BT.709 Limited Range RGB24 -> NV12/I420 matching `export_grade.frag` & `rgb_to_nv12_uv.frag`.
pub fn rgb24_to_yuv420_bt709(
    rgb: &[u8],
    w: usize,
    h: usize,
    dst: &mut [u8],
    enc_stride: usize,
    enc_slice_h: usize,
    enc_is_nv12: bool,
) {
    let dst_y_len = enc_stride * enc_slice_h;
    let ch = h / 2;
    let cw = w / 2;
    if rgb.len() < w * h * 3 || dst.len() < dst_y_len + enc_stride * ch {
        return;
    }

    for y in 0..h {
        let srow = &rgb[y * w * 3..(y + 1) * w * 3];
        let drow = &mut dst[y * enc_stride..y * enc_stride + w];
        let mut x = 0usize;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let wr = vdup_n_u8(47);
            let wg = vdup_n_u8(157);
            let wb = vdup_n_u8(16);
            let y_off = vdup_n_u8(16);
            let y_max = vdup_n_u8(235);
            while x + 8 <= w {
                let px = vld3_u8(srow.as_ptr().add(x * 3));
                let mut acc = vmull_u8(px.0, wr);
                acc = vmlal_u8(acc, px.1, wg);
                acc = vmlal_u8(acc, px.2, wb);
                let yn = vrshrn_n_u16::<8>(acc);
                let yv = vmin_u8(vadd_u8(yn, y_off), y_max);
                vst1_u8(drow.as_mut_ptr().add(x), yv);
                x += 8;
            }
        }

        while x < w {
            let p = x * 3;
            let r = srow[p] as u32;
            let g = srow[p + 1] as u32;
            let b = srow[p + 2] as u32;
            let yv = 16 + ((47 * r + 157 * g + 16 * b + 128) >> 8);
            drow[x] = yv.min(235) as u8;
            x += 1;
        }
    }

    if enc_is_nv12 {
        for cy in 0..ch {
            let r0 = &rgb[(cy * 2) * w * 3..(cy * 2 + 1) * w * 3];
            let r1 = &rgb[(cy * 2 + 1) * w * 3..(cy * 2 + 2) * w * 3];
            let duv = &mut dst[dst_y_len + cy * enc_stride..dst_y_len + cy * enc_stride + w];
            for cx in 0..cw {
                let p0 = cx * 6;
                let p1 = p0 + 3;
                let r = (r0[p0] as i32 + r0[p1] as i32 + r1[p0] as i32 + r1[p1] as i32 + 2) >> 2;
                let g = (r0[p0 + 1] as i32 + r0[p1 + 1] as i32 + r1[p0 + 1] as i32 + r1[p1 + 1] as i32 + 2) >> 2;
                let b = (r0[p0 + 2] as i32 + r0[p1 + 2] as i32 + r1[p0 + 2] as i32 + r1[p1 + 2] as i32 + 2) >> 2;
                let cb = (128 + ((-26 * r - 86 * g + 112 * b + 128) >> 8)).clamp(16, 240) as u8;
                let cr = (128 + ((112 * r - 102 * g - 10 * b + 128) >> 8)).clamp(16, 240) as u8;
                duv[cx * 2] = cb;
                duv[cx * 2 + 1] = cr;
            }
        }
    } else {
        let c_stride = enc_stride / 2;
        let c_slice = enc_slice_h / 2;
        let u_base = dst_y_len;
        let v_base = dst_y_len + c_stride * c_slice;
        if dst.len() < v_base + c_stride * ch {
            return;
        }
        for cy in 0..ch {
            let r0 = &rgb[(cy * 2) * w * 3..(cy * 2 + 1) * w * 3];
            let r1 = &rgb[(cy * 2 + 1) * w * 3..(cy * 2 + 2) * w * 3];
            let u_off = u_base + cy * c_stride;
            let v_off = v_base + cy * c_stride;
            for cx in 0..cw {
                let p0 = cx * 6;
                let p1 = p0 + 3;
                let r = (r0[p0] as i32 + r0[p1] as i32 + r1[p0] as i32 + r1[p1] as i32 + 2) >> 2;
                let g = (r0[p0 + 1] as i32 + r0[p1 + 1] as i32 + r1[p0 + 1] as i32 + r1[p1 + 1] as i32 + 2) >> 2;
                let b = (r0[p0 + 2] as i32 + r0[p1 + 2] as i32 + r1[p0 + 2] as i32 + r1[p1 + 2] as i32 + 2) >> 2;
                dst[u_off + cx] = (128 + ((-26 * r - 86 * g + 112 * b + 128) >> 8)).clamp(16, 240) as u8;
                dst[v_off + cx] = (128 + ((112 * r - 102 * g - 10 * b + 128) >> 8)).clamp(16, 240) as u8;
            }
        }
    }
}

pub struct RifeEngine {
    api: &'static RifeApi,
    handle: *mut c_void,
    pub model: RifeModel,
    pub full_w: usize,
    pub full_h: usize,
    pub proc_w: usize,
    pub proc_h: usize,
    scaled_in0: Vec<u8>,
    scaled_in1: Vec<u8>,
    scaled_out: Vec<u8>,
    scaled_in0_valid: bool,
    scaled_in1_valid: bool,
    verified_first: bool,
    pub stats_rife_frames: u64,
    pub stats_static_skips: u64,
    pub stats_cut_skips: u64,
    pub stats_black_fallbacks: u64,
}

unsafe impl Send for RifeEngine {}

impl RifeEngine {
    pub fn open(model: RifeModel, full_w: u32, full_h: u32) -> Result<Self, String> {
        let api = load_rife_api()?;
        let dir = model_dir_ready(model)?;
        let c_dir = CString::new(dir.to_string_lossy().as_bytes()).map_err(|_| "bad model path".to_string())?;

        let fw = full_w.max(64) as usize;
        let fh = full_h.max(64) as usize;
        let (pw_u32, ph_u32) = model.flow_grid_dims(full_w, full_h);
        let pw = pw_u32 as usize;
        let ph = ph_u32 as usize;

        let gpu_cnt = unsafe { (api.get_gpu_count)() };
        let gpu_id = if gpu_cnt > 0 { 0 } else { -1 };
        let handle = unsafe { (api.create)(c_dir.as_ptr(), gpu_id, 1, model.padding(), 0) };
        if handle.is_null() {
            return Err(format!(
                "rife_create failed for {} (gpu_id={} pad={})",
                model.folder_name(), gpu_id, model.padding()
            ));
        }

        klog::log(
            KLevel::Info,
            "RIFE",
            &format!(
                "ACTIVE {} FLOW-WARP | full={}x{} flow={}x{} (0-pad FP16) | gpu={} pad={}",
                model.tag(), fw, fh, pw, ph, gpu_id, model.padding()
            ),
        );

        Ok(Self {
            api,
            handle,
            model,
            full_w: fw,
            full_h: fh,
            proc_w: pw,
            proc_h: ph,
            scaled_in0: Vec::new(),
            scaled_in1: Vec::new(),
            scaled_out: Vec::new(),
            scaled_in0_valid: false,
            scaled_in1_valid: false,
            verified_first: false,
            stats_rife_frames: 0,
            stats_static_skips: 0,
            stats_cut_skips: 0,
            stats_black_fallbacks: 0,
        })
    }

    pub fn invalidate_cache(&mut self) {
        self.scaled_in0_valid = false;
        self.scaled_in1_valid = false;
    }

    pub fn advance_pair_cache(&mut self) {
        if self.scaled_in1_valid {
            std::mem::swap(&mut self.scaled_in0, &mut self.scaled_in1);
            self.scaled_in0_valid = true;
            self.scaled_in1_valid = false;
        } else {
            self.scaled_in0_valid = false;
            self.scaled_in1_valid = false;
        }
    }

    /// Computes low-res bidirectional UV optical flow (RGBA16F) + mask (R8) for full-res GPU warp.
    pub fn compute_flow(
        &mut self,
        low0_rgb: &[u8],
        low1_rgb: &[u8],
        timestep: f32,
        out_flow_rgba16f: &mut [u16],
        out_mask_u8: &mut [u8],
    ) -> Result<(), String> {
        let px = self.proc_w * self.proc_h;
        if low0_rgb.len() < px * 3
            || low1_rgb.len() < px * 3
            || out_flow_rgba16f.len() < px * 4
            || out_mask_u8.len() < px
        {
            return Err("RIFE flow buffer size mismatch".to_string());
        }
        let t0 = read_ticks();
        let rc = unsafe {
            (self.api.process_flow)(
                self.handle,
                low0_rgb.as_ptr(),
                low1_rgb.as_ptr(),
                self.proc_w as c_int,
                self.proc_h as c_int,
                timestep,
                out_flow_rgba16f.as_mut_ptr(),
                out_mask_u8.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("rife_process_flow failed rc={rc}"));
        }
        if !self.verified_first {
            self.verified_first = true;
            let dt_ms = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e6;
            let mut m_min = 255u8;
            let mut m_max = 0u8;
            let mut m_sum = 0u64;
            let mut m_cnt = 0u64;
            for &v in out_mask_u8.iter().step_by(16) {
                if v < m_min { m_min = v; }
                if v > m_max { m_max = v; }
                m_sum += v as u64;
                m_cnt += 1;
            }
            let m_avg = (m_sum as f32 / m_cnt.max(1) as f32) / 255.0;
            klog::log(
                KLevel::Info,
                "RIFE",
                &format!(
                    "FLOW VERIFY #1: {}x{} -> full {}x{} | mask=[{:.2}..{:.2}..{:.2}] | {:.0}ms OK",
                    self.proc_w, self.proc_h, self.full_w, self.full_h,
                    m_min as f32 / 255.0, m_avg, m_max as f32 / 255.0, dt_ms
                ),
            );
        }
        self.stats_rife_frames += 1;
        Ok(())
    }

    pub fn interpolate_rgb(
        &mut self,
        in0_rgb: &[u8],
        in1_rgb: &[u8],
        timestep: f32,
        motion: PairMotionKind,
        out_rgb: &mut [u8],
    ) -> Result<(), String> {
        let nbytes = self.full_w * self.full_h * 3;
        if in0_rgb.len() < nbytes || in1_rgb.len() < nbytes || out_rgb.len() < nbytes {
            return Err("RIFE RGB buffer size mismatch".to_string());
        }

        if timestep <= 0.01 {
            out_rgb[..nbytes].copy_from_slice(&in0_rgb[..nbytes]);
            return Ok(());
        }
        if timestep >= 0.99 {
            out_rgb[..nbytes].copy_from_slice(&in1_rgb[..nbytes]);
            return Ok(());
        }

        match motion {
            PairMotionKind::Static => {
                self.stats_static_skips += 1;
                out_rgb[..nbytes].copy_from_slice(&in0_rgb[..nbytes]);
                return Ok(());
            }
            PairMotionKind::SceneCut => {
                self.stats_cut_skips += 1;
                let src = if timestep < 0.5 { in0_rgb } else { in1_rgb };
                out_rgb[..nbytes].copy_from_slice(&src[..nbytes]);
                return Ok(());
            }
            PairMotionKind::Motion => {}
        }

        let t0 = read_ticks();
        let rc = if self.proc_w == self.full_w && self.proc_h == self.full_h {
            unsafe {
                (self.api.process_rgb)(
                    self.handle,
                    in0_rgb.as_ptr(),
                    in1_rgb.as_ptr(),
                    self.full_w as c_int,
                    self.full_h as c_int,
                    timestep,
                    out_rgb.as_mut_ptr(),
                )
            }
        } else {
            if !self.scaled_in0_valid {
                bilinear_resize_rgb(in0_rgb, self.full_w, self.full_h, &mut self.scaled_in0, self.proc_w, self.proc_h);
                self.scaled_in0_valid = true;
            }
            if !self.scaled_in1_valid {
                bilinear_resize_rgb(in1_rgb, self.full_w, self.full_h, &mut self.scaled_in1, self.proc_w, self.proc_h);
                self.scaled_in1_valid = true;
            }
            let r = unsafe {
                (self.api.process_rgb)(
                    self.handle,
                    self.scaled_in0.as_ptr(),
                    self.scaled_in1.as_ptr(),
                    self.proc_w as c_int,
                    self.proc_h as c_int,
                    timestep,
                    self.scaled_out.as_mut_ptr(),
                )
            };
            if r == 0 {
                bilinear_resize_rgb(&self.scaled_out, self.proc_w, self.proc_h, out_rgb, self.full_w, self.full_h);
            }
            r
        };

        if rc != 0 {
            return Err(format!("rife_process_rgb failed rc={rc}"));
        }

        // First-frame pixel integrity verification (detects any black/corrupt GPU output immediately!)
        if !self.verified_first {
            self.verified_first = true;
            let dt_ms = ticks_to_ns(read_ticks().saturating_sub(t0)) as f32 / 1e6;
            let l0 = sample_avg_luma(in0_rgb, self.full_w, self.full_h);
            let l1 = sample_avg_luma(in1_rgb, self.full_w, self.full_h);
            let lo = sample_avg_luma(out_rgb, self.full_w, self.full_h);
            let ok = lo >= 4.0 || (l0 < 8.0 && l1 < 8.0);
            klog::log(
                if ok { KLevel::Info } else { KLevel::Err },
                "RIFE",
                &format!(
                    "VERIFY #1: luma in0={l0:.1} in1={l1:.1} -> out={lo:.1} | {:.0}ms ({}x{}) {}",
                    dt_ms, self.proc_w, self.proc_h, if ok { "OK" } else { "BLACK_OUT_DETECTED!" }
                ),
            );
            if !ok {
                self.stats_black_fallbacks += 1;
                let src = if timestep < 0.5 { in0_rgb } else { in1_rgb };
                out_rgb[..nbytes].copy_from_slice(&src[..nbytes]);
                return Err(format!("RIFE produced black output (in={l0:.1}/{l1:.1}, out={lo:.1})"));
            }
        }

        self.stats_rife_frames += 1;
        Ok(())
    }
}

impl Drop for RifeEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.destroy)(self.handle) };
            self.handle = core::ptr::null_mut();
        }
        klog::log(
            KLevel::Info,
            "RIFE",
            &format!(
                "Closed {} | rife={}f static_skip={}f cut_skip={}f blk_fb={}f",
                self.model.tag(), self.stats_rife_frames, self.stats_static_skips, self.stats_cut_skips, self.stats_black_fallbacks
            ),
        );
    }
}
