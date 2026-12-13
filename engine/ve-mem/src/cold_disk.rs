use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct RamBudget {
    pub total_mb: u64,
    pub avail_mb: u64,
    pub engine_cap_mb: u64,
}

pub fn probe_ram_budget() -> RamBudget {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    if let Ok(txt) = fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
            }
        }
    }
    let total_mb = total_kb / 1024;
    let avail_mb = avail_kb / 1024;
    let cap_mb = ((avail_mb as f64 * 0.30) as u64).clamp(48, 256);
    RamBudget {
        total_mb,
        avail_mb,
        engine_cap_mb: cap_mb,
    }
}

pub fn verify_cold_tmp_mmap(cache_dir: &str) -> Result<String, String> {
    let tmp_root = PathBuf::from(cache_dir).join("magma_tmp");
    fs::create_dir_all(&tmp_root).map_err(|e| format!("mkdir tmp: {e}"))?;
    let probe_file = tmp_root.join("m1_cold_probe.bin");

    let chunk_size: usize = 256 * 1024; // 256 KiB test chunk
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&probe_file)
            .map_err(|e| format!("open tmp: {e}"))?;
        let pattern = vec![0x5Au8; chunk_size];
        f.write_all(&pattern).map_err(|e| format!("write tmp: {e}"))?;
        let fd = f.as_raw_fd();

        unsafe {
            let ptr = libc::mmap(
                core::ptr::null_mut(),
                chunk_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if ptr == libc::MAP_FAILED {
                return Err("mmap failed".to_string());
            }
            let first = *(ptr as *const u8);
            let last = *((ptr as *const u8).add(chunk_size - 1));
            libc::madvise(ptr, chunk_size, libc::MADV_DONTNEED);
            libc::munmap(ptr, chunk_size);
            libc::posix_fadvise(fd, 0, chunk_size as libc::off_t, libc::POSIX_FADV_DONTNEED);
            if first != 0x5A || last != 0x5A {
                return Err("mmap verify mismatch".to_string());
            }
        }
    }

    let _ = fs::remove_file(&probe_file);
    Ok("OK (256KB mmap + MADV/FADV_DONTNEED + probe wiped)".to_string())
}

pub fn cleanup_tmp_dir(path: &Path) {
    let _ = fs::remove_dir_all(path);
}
