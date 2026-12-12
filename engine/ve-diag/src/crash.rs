use crate::klog::{self, KLevel, StackBuf};
use core::fmt::Write as _;
use std::ffi::{CStr, c_char, c_void};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

static mut CRASH_PATH_BUF: [u8; 256] = [0u8; 256];
static INSTALLED: AtomicBool = AtomicBool::new(false);
static CRASH_COUNT: AtomicI32 = AtomicI32::new(0);

unsafe fn cstr_trunc<'a>(p: *const c_char, max_len: usize) -> &'a str {
    if p.is_null() {
        return "?";
    }
    let bytes = unsafe { CStr::from_ptr(p) }.to_bytes();
    let n = bytes.len().min(max_len);
    core::str::from_utf8(&bytes[..n]).unwrap_or("?")
}

unsafe fn read_comm_stack(buf: &mut [u8; 32]) -> &str {
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat,
            libc::AT_FDCWD,
            c"/proc/self/comm".as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC,
            0,
        )
    } as libc::c_int;
    if fd >= 0 {
        let r = unsafe { libc::syscall(libc::SYS_read, fd, buf.as_mut_ptr(), buf.len() - 1) };
        unsafe { libc::syscall(libc::SYS_close, fd) };
        if r > 0 {
            let slice = &buf[..r as usize];
            let end = slice
                .iter()
                .position(|&b| b == b'\n' || b == 0)
                .unwrap_or(slice.len());
            if let Ok(s) = core::str::from_utf8(&slice[..end]) {
                return s;
            }
        }
    }
    "?"
}

// 100% Async-Signal-Safe (zero heap allocations inside signal handler — ktrace architecture)
extern "C" fn crash_signal_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut c_void,
) {
    if CRASH_COUNT.fetch_add(1, Ordering::SeqCst) < 4 {
        unsafe {
            let path_ptr = core::ptr::addr_of!(CRASH_PATH_BUF) as *const c_char;
            let fd = libc::syscall(
                libc::SYS_openat,
                libc::AT_FDCWD,
                path_ptr,
                libc::O_CREAT | libc::O_WRONLY | libc::O_TRUNC | libc::O_CLOEXEC,
                0o600,
            ) as libc::c_int;
            if fd >= 0 {
                let mut cbuf = [0u8; 32];
                let comm = read_comm_stack(&mut cbuf);
                let fault_addr = if info.is_null() {
                    0u64
                } else {
                    (*info).si_addr() as u64
                };

                let mut pc: usize = 0;
                let mut lr: usize = 0;
                let mut sp: usize = 0;
                #[cfg(target_arch = "aarch64")]
                if !uctx.is_null() {
                    let uc = &*(uctx as *const libc::ucontext_t);
                    pc = uc.uc_mcontext.pc as usize;
                    lr = uc.uc_mcontext.regs[30] as usize;
                    sp = uc.uc_mcontext.sp as usize;
                }

                let mut pc_dli: libc::Dl_info = core::mem::zeroed();
                let mut lr_dli: libc::Dl_info = core::mem::zeroed();
                let has_pc = pc != 0 && libc::dladdr(pc as *const c_void, &mut pc_dli) != 0;
                let has_lr = lr != 0 && libc::dladdr(lr as *const c_void, &mut lr_dli) != 0;
                let pf = if has_pc { cstr_trunc(pc_dli.dli_fname, 80) } else { "?" };
                let po = if has_pc && !pc_dli.dli_fbase.is_null() {
                    pc.saturating_sub(pc_dli.dli_fbase as usize)
                } else {
                    0
                };
                let ps = if has_pc { cstr_trunc(pc_dli.dli_sname, 64) } else { "?" };
                let lf = if has_lr { cstr_trunc(lr_dli.dli_fname, 80) } else { "?" };
                let lo = if has_lr && !lr_dli.dli_fbase.is_null() {
                    lr.saturating_sub(lr_dli.dli_fbase as usize)
                } else {
                    0
                };
                let ls = if has_lr { cstr_trunc(lr_dli.dli_sname, 64) } else { "?" };

                let mut sb = StackBuf::<1024>::new();
                let _ = write!(
                    sb,
                    "=== MAGMA KTRACE CRASH BLACKBOX ===\n\
                     SIG={sig} PID={} TID={} COMM={comm} FAULT_ADDR=0x{fault_addr:x}\n\
                     PC=0x{pc:x} ({pf}+0x{po:x} sym={ps})\n\
                     LR=0x{lr:x} ({lf}+0x{lo:x} sym={ls}) SP=0x{sp:x}\n",
                    libc::getpid(),
                    libc::syscall(libc::SYS_gettid) as libc::c_int,
                );
                let b = sb.as_bytes();
                let _ = libc::syscall(libc::SYS_write, fd, b.as_ptr(), b.len());
                let _ = libc::fsync(fd);
                libc::syscall(libc::SYS_close, fd);
            }
        }
    }

    unsafe {
        let mut dfl: libc::sigaction = core::mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        libc::sigaction(sig, &dfl, core::ptr::null_mut());
        libc::raise(sig);
    }
}

pub fn install_blackbox(cache_dir: &str) -> Option<String> {
    let crash_file = PathBuf::from(cache_dir).join("magma_last_crash.log");
    let prev = fs::read_to_string(&crash_file).ok();
    if prev.is_some() {
        let _ = fs::remove_file(&crash_file);
    }

    if !INSTALLED.swap(true, Ordering::SeqCst) {
        let bytes = crash_file.to_string_lossy().as_bytes().to_vec();
        let copy_len = bytes.len().min(255);
        unsafe {
            let dst = core::ptr::addr_of_mut!(CRASH_PATH_BUF) as *mut u8;
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len);
            *dst.add(copy_len) = 0;

            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESETHAND;
            sa.sa_sigaction = crash_signal_handler as *const () as usize;
            libc::sigemptyset(&mut sa.sa_mask);

            for &sig in &[
                libc::SIGSEGV,
                libc::SIGABRT,
                libc::SIGBUS,
                libc::SIGFPE,
                libc::SIGILL,
            ] {
                libc::sigaction(sig, &sa, core::ptr::null_mut());
            }
        }

        let panic_file = crash_file.clone();
        std::panic::set_hook(Box::new(move |info| {
            let msg = format!("RUST PANIC: {info}");
            klog::log(KLevel::Crit, "PANIC", &msg);
            let mut dump =
                format!("=== MAGMA RUST PANIC BLACKBOX ===\n{msg}\n--- LAST KERNEL LOGS ---\n");
            for line in klog::snapshot_last_raw(32) {
                dump.push_str(&line);
                dump.push('\n');
            }
            let _ = fs::write(&panic_file, dump);
        }));

        klog::log(
            KLevel::Info,
            "BLACKBOX",
            "Kernel v6 ktrace blackbox active (ARM64 PC/LR/SP + dladdr + Panic hook)",
        );
    }

    if let Some(ref txt) = prev {
        for line in txt.lines() {
            klog::log(KLevel::Crit, "PREVCRSH", line);
        }
    }
    prev
}
