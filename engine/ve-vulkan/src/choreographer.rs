use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

const ALOOPER_PREPARE_ALLOW_NON_CALLBACKS: libc::c_int = 1;

type LooperPrepareFn = unsafe extern "C" fn(libc::c_int) -> *mut c_void;
type LooperPollOnceFn = unsafe extern "C" fn(
    libc::c_int,
    *mut libc::c_int,
    *mut libc::c_int,
    *mut *mut c_void,
) -> libc::c_int;
type ChoreoGetInstanceFn = unsafe extern "C" fn() -> *mut c_void;
type ChoreoCallback = unsafe extern "C" fn(libc::c_long, *mut c_void);
type ChoreoPostFn = unsafe extern "C" fn(*mut c_void, ChoreoCallback, *mut c_void);

struct VsyncSlot {
    fired: AtomicBool,
    frame_time_ns: AtomicI64,
}

unsafe extern "C" fn on_vsync(frame_time_ns: libc::c_long, data: *mut c_void) {
    if !data.is_null() {
        let slot = unsafe { &*(data as *const VsyncSlot) };
        slot.frame_time_ns.store(frame_time_ns as i64, Ordering::Relaxed);
        slot.fired.store(true, Ordering::Release);
    }
}

pub struct ChoreographerPacer {
    lib: *mut c_void,
    choreo: *mut c_void,
    poll_once: LooperPollOnceFn,
    post_cb: ChoreoPostFn,
    slot: Box<VsyncSlot>,
}

impl ChoreographerPacer {
    /// Must be called on the dedicated Vulkan render thread.
    pub fn init_on_current_thread() -> Result<Self, &'static str> {
        unsafe {
            let lib = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err("dlopen_libandroid_null");
            }
            let p_prep = libc::dlsym(lib, c"ALooper_prepare".as_ptr());
            let p_poll = libc::dlsym(lib, c"ALooper_pollOnce".as_ptr());
            let p_get = libc::dlsym(lib, c"AChoreographer_getInstance".as_ptr());
            let p_post = libc::dlsym(lib, c"AChoreographer_postFrameCallback".as_ptr());
            if p_prep.is_null() || p_poll.is_null() || p_get.is_null() || p_post.is_null() {
                libc::dlclose(lib);
                return Err("dlsym_choreographer_missing");
            }
            let prep: LooperPrepareFn = core::mem::transmute(p_prep);
            let poll_once: LooperPollOnceFn = core::mem::transmute(p_poll);
            let get_inst: ChoreoGetInstanceFn = core::mem::transmute(p_get);
            let post_cb: ChoreoPostFn = core::mem::transmute(p_post);

            let looper = prep(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
            if looper.is_null() {
                libc::dlclose(lib);
                return Err("alooper_prepare_null");
            }
            let choreo = get_inst();
            if choreo.is_null() {
                libc::dlclose(lib);
                return Err("achoreographer_null");
            }
            Ok(Self {
                lib,
                choreo,
                poll_once,
                post_cb,
                slot: Box::new(VsyncSlot {
                    fired: AtomicBool::new(false),
                    frame_time_ns: AtomicI64::new(0),
                }),
            })
        }
    }

    /// Waits for the next hardware VSync edge without stuffing SurfaceFlinger's FIFO queue.
    pub fn wait_next_vsync(&mut self, stop: &AtomicBool) -> Option<i64> {
        self.slot.fired.store(false, Ordering::Release);
        let ptr = (&*self.slot as *const VsyncSlot) as *mut c_void;
        unsafe {
            (self.post_cb)(self.choreo, on_vsync, ptr);
        }
        while !stop.load(Ordering::Relaxed) {
            if self.slot.fired.load(Ordering::Acquire) {
                return Some(self.slot.frame_time_ns.load(Ordering::Relaxed));
            }
            unsafe {
                let _ = (self.poll_once)(
                    35,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                );
            }
            if self.slot.fired.load(Ordering::Acquire) {
                return Some(self.slot.frame_time_ns.load(Ordering::Relaxed));
            }
        }
        None
    }
}

impl Drop for ChoreographerPacer {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.lib);
        }
    }
}
