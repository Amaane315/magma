use std::ffi::c_void;
use std::sync::Mutex;

type GetManagerFn = unsafe extern "C" fn() -> *mut c_void;
type CreateSessionFn = unsafe extern "C" fn(*mut c_void, *const i32, usize, i64) -> *mut c_void;
type ReportWorkFn = unsafe extern "C" fn(*mut c_void, i64) -> i32;
type CloseSessionFn = unsafe extern "C" fn(*mut c_void);

type ThermalAcquireFn = unsafe extern "C" fn() -> *mut c_void;
type ThermalStatusFn = unsafe extern "C" fn(*mut c_void) -> i32;
type ThermalReleaseFn = unsafe extern "C" fn(*mut c_void);

#[inline]
pub fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

pub struct AdpfSession {
    lib: *mut c_void,
    session: *mut c_void,
    report_fn: ReportWorkFn,
    close_fn: CloseSessionFn,
    call_lock: Mutex<()>,
}

unsafe impl Send for AdpfSession {}
unsafe impl Sync for AdpfSession {}

impl AdpfSession {
    pub fn start(tids: &[i32], target_work_ns: i64) -> Option<Self> {
        Self::start_diag(tids, target_work_ns).ok()
    }

    pub fn start_diag(tids: &[i32], target_work_ns: i64) -> Result<Self, &'static str> {
        if tids.is_empty() {
            return Err("empty_tids");
        }
        unsafe {
            let lib = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err("dlopen_libandroid_null");
            }
            let p_get = libc::dlsym(lib, c"APerformanceHint_getManager".as_ptr());
            let p_create = libc::dlsym(lib, c"APerformanceHint_createSession".as_ptr());
            let p_report = libc::dlsym(lib, c"APerformanceHint_reportActualWorkDuration".as_ptr());
            let p_close = libc::dlsym(lib, c"APerformanceHint_closeSession".as_ptr());
            if p_get.is_null() || p_create.is_null() || p_report.is_null() || p_close.is_null() {
                libc::dlclose(lib);
                return Err("dlsym_missing");
            }
            let get_fn: GetManagerFn = core::mem::transmute(p_get);
            let create_fn: CreateSessionFn = core::mem::transmute(p_create);
            let report_fn: ReportWorkFn = core::mem::transmute(p_report);
            let close_fn: CloseSessionFn = core::mem::transmute(p_close);

            let mgr = get_fn();
            if mgr.is_null() {
                libc::dlclose(lib);
                return Err("oem_powerhal_mgr_null");
            }
            let session = create_fn(mgr, tids.as_ptr(), tids.len(), target_work_ns);
            if session.is_null() {
                libc::dlclose(lib);
                return Err("oem_session_null");
            }
            Ok(Self {
                lib,
                session,
                report_fn,
                close_fn,
                call_lock: Mutex::new(()),
            })
        }
    }

    #[inline]
    pub fn report_work_ns(&self, actual_ns: i64) {
        if actual_ns > 0 {
            if let Ok(_g) = self.call_lock.lock() {
                unsafe {
                    let _ = (self.report_fn)(self.session, actual_ns);
                }
            }
        }
    }
}

impl Drop for AdpfSession {
    fn drop(&mut self) {
        unsafe {
            (self.close_fn)(self.session);
            libc::dlclose(self.lib);
        }
    }
}

pub struct ThermalMonitor {
    lib: *mut c_void,
    mgr: *mut c_void,
    status_fn: ThermalStatusFn,
    release_fn: ThermalReleaseFn,
}

unsafe impl Send for ThermalMonitor {}
unsafe impl Sync for ThermalMonitor {}

impl ThermalMonitor {
    pub fn open() -> Option<Self> {
        unsafe {
            let lib = libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return None;
            }
            let p_acq = libc::dlsym(lib, c"AThermal_acquireManager".as_ptr());
            let p_stat = libc::dlsym(lib, c"AThermal_getCurrentThermalStatus".as_ptr());
            let p_rel = libc::dlsym(lib, c"AThermal_releaseManager".as_ptr());
            if p_acq.is_null() || p_stat.is_null() || p_rel.is_null() {
                libc::dlclose(lib);
                return None;
            }
            let acq_fn: ThermalAcquireFn = core::mem::transmute(p_acq);
            let status_fn: ThermalStatusFn = core::mem::transmute(p_stat);
            let release_fn: ThermalReleaseFn = core::mem::transmute(p_rel);
            let mgr = acq_fn();
            if mgr.is_null() {
                libc::dlclose(lib);
                return None;
            }
            Some(Self {
                lib,
                mgr,
                status_fn,
                release_fn,
            })
        }
    }

    pub fn status_label(&self) -> &'static str {
        let code = unsafe { (self.status_fn)(self.mgr) };
        match code {
            0 => "COOL",
            1 => "LIGHT",
            2 => "MOD",
            3 => "SEVERE",
            4 => "CRIT",
            5 | 6 => "EMERG",
            _ => "N/A",
        }
    }
}

impl Drop for ThermalMonitor {
    fn drop(&mut self) {
        unsafe {
            (self.release_fn)(self.mgr);
            libc::dlclose(self.lib);
        }
    }
}
