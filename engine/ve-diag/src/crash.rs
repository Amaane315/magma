use crate::klog::{self, KLevel};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

static mut CRASH_PATH_BUF: [u8; 256] = [0u8; 256];
static INSTALLED: AtomicBool = AtomicBool::new(false);

fn write_str_fd(fd: i32, s: &[u8]) {
    unsafe {
        let _ = libc::write(fd, s.as_ptr() as *const libc::c_void, s.len());
    }
}

fn write_hex_fd(fd: i32, mut val: u64) {
    let hex = b"0123456789abcdef";
    let mut buf = [b'0'; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    for i in (2..18).rev() {
        buf[i] = hex[(val & 0xF) as usize];
        val >>= 4;
    }
    write_str_fd(fd, &buf);
}

fn write_dec_fd(fd: i32, mut val: i32) {
    let mut buf = [0u8; 16];
    let mut i = 15usize;
    let neg = val < 0;
    let mut u = if neg { val.wrapping_neg() as u32 } else { val as u32 };
    if u == 0 {
        buf[i] = b'0';
        i -= 1;
    } else {
        while u > 0 {
            buf[i] = b'0' + (u % 10) as u8;
            u /= 10;
            i -= 1;
        }
    }
    if neg {
        buf[i] = b'-';
        i -= 1;
    }
    write_str_fd(fd, &buf[i + 1..]);
}

extern "C" fn crash_signal_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    _ucontext: *mut libc::c_void,
) {
    unsafe {
        let path_ptr = core::ptr::addr_of!(CRASH_PATH_BUF) as *const libc::c_char;
        let fd = libc::open(
            path_ptr,
            libc::O_CREAT | libc::O_WRONLY | libc::O_TRUNC,
            0o600,
        );
        if fd >= 0 {
            write_str_fd(fd, b"=== MAGMA NATIVE CRASH BLACKBOX ===\nSIGNAL: ");
            write_dec_fd(fd, sig);
            write_str_fd(fd, b"\nFAULT_ADDR: ");
            if !info.is_null() {
                let addr = (*info).si_addr() as u64;
                write_hex_fd(fd, addr);
            } else {
                write_str_fd(fd, b"0x0");
            }
            write_str_fd(fd, b"\nSTATUS: Caught by ve-diag sigaction blackbox\n");
            let _ = libc::fsync(fd);
            libc::close(fd);
        }

        // Restore default handler and re-raise so Android tombstone still generates cleanly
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
            let mut dump = format!("=== MAGMA RUST PANIC BLACKBOX ===\n{msg}\n--- LAST KERNEL LOGS ---\n");
            for line in klog::snapshot_last_raw(32) {
                dump.push_str(&line);
                dump.push('\n');
            }
            let _ = fs::write(&panic_file, dump);
        }));

        klog::log(
            KLevel::Info,
            "BLACKBOX",
            "Installed sigaction (SIGSEGV/ABRT/BUS/FPE/ILL) + Rust panic hook",
        );
    }

    if let Some(ref txt) = prev {
        for line in txt.lines() {
            klog::log(KLevel::Crit, "PREVCRSH", line);
        }
    }
    prev
}
