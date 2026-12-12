#[derive(Debug, Clone)]
pub struct Mp4ProbeInfo {
    pub file_size_bytes: u64,
    pub duration_sec: f32,
    pub width: u32,
    pub height: u32,
    pub total_frames: u32,
    pub keyframes: u32,
    pub fps: f32,
    pub avg_gop: u32,
    pub needs_proxy: bool,
}

fn pread_exact(fd: i32, offset: u64, buf: &mut [u8]) -> bool {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pread(
                fd,
                buf[done..].as_mut_ptr() as *mut libc::c_void,
                buf.len() - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n <= 0 {
            return false;
        }
        done += n as usize;
    }
    true
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn be_u64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[derive(Default)]
struct ScanAcc {
    duration_sec: f32,
    width: u32,
    height: u32,
    video_frames: u32,
    keyframes: u32,
    in_video_trak: bool,
}

fn scan_boxes(fd: i32, start: u64, end: u64, depth: u32, acc: &mut ScanAcc) {
    if depth > 6 || start >= end {
        return;
    }
    let mut off = start;
    let mut hdr = [0u8; 8];
    let mut ext = [0u8; 8];
    let mut guard = 0u32;

    while off + 8 <= end && guard < 512 {
        guard += 1;
        if !pread_exact(fd, off, &mut hdr) {
            break;
        }
        let raw_size = be_u32(&hdr[0..4]) as u64;
        let kind = &hdr[4..8];
        let (box_size, header_len) = if raw_size == 1 {
            if off + 16 > end || !pread_exact(fd, off + 8, &mut ext) {
                break;
            }
            (be_u64(&ext), 16u64)
        } else if raw_size == 0 {
            (end - off, 8u64)
        } else {
            (raw_size, 8u64)
        };

        if box_size < header_len || off + box_size > end {
            break;
        }

        let payload = off + header_len;
        let payload_len = box_size - header_len;

        match kind {
            b"moov" | b"mdia" | b"minf" | b"stbl" => {
                scan_boxes(fd, payload, off + box_size, depth + 1, acc);
            }
            b"trak" => {
                acc.in_video_trak = false;
                scan_boxes(fd, payload, off + box_size, depth + 1, acc);
            }
            b"mvhd" if payload_len >= 24 => {
                let mut b = [0u8; 36];
                let to_read = (payload_len as usize).min(36);
                if pread_exact(fd, payload, &mut b[..to_read]) {
                    let ver = b[0];
                    if ver == 0 && to_read >= 20 {
                        let ts = be_u32(&b[12..16]);
                        let dur = be_u32(&b[16..20]);
                        if ts > 0 {
                            acc.duration_sec = dur as f32 / ts as f32;
                        }
                    } else if ver == 1 && to_read >= 32 {
                        let ts = be_u32(&b[20..24]);
                        let dur = be_u64(&b[24..32]);
                        if ts > 0 {
                            acc.duration_sec = dur as f32 / ts as f32;
                        }
                    }
                }
            }
            b"tkhd" if payload_len >= 84 => {
                let mut b = [0u8; 96];
                let to_read = (payload_len as usize).min(96);
                if pread_exact(fd, payload, &mut b[..to_read]) {
                    let ver = b[0];
                    let (w, h) = if ver == 0 && to_read >= 84 {
                        (be_u32(&b[76..80]) >> 16, be_u32(&b[80..84]) >> 16)
                    } else if ver == 1 && to_read >= 96 {
                        (be_u32(&b[88..92]) >> 16, be_u32(&b[92..96]) >> 16)
                    } else {
                        (0, 0)
                    };
                    if w > 0 && h > 0 {
                        acc.in_video_trak = true;
                        if w >= acc.width {
                            acc.width = w;
                            acc.height = h;
                        }
                    }
                }
            }
            b"stss" if acc.in_video_trak && payload_len >= 8 => {
                let mut b = [0u8; 8];
                if pread_exact(fd, payload, &mut b) {
                    acc.keyframes = be_u32(&b[4..8]);
                }
            }
            b"stsz" if acc.in_video_trak && payload_len >= 12 => {
                let mut b = [0u8; 12];
                if pread_exact(fd, payload, &mut b) {
                    acc.video_frames = be_u32(&b[8..12]);
                }
            }
            _ => {}
        }

        off += box_size;
    }
}

pub fn probe_mp4_fd(fd: i32) -> Result<Mp4ProbeInfo, String> {
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err("fstat failed on SAF fd".to_string());
    }
    let file_size = st.st_size.max(0) as u64;
    if file_size < 16 {
        return Err("file too small".to_string());
    }

    let mut acc = ScanAcc::default();
    scan_boxes(fd, 0, file_size, 0, &mut acc);

    let dur = if acc.duration_sec > 0.05 {
        acc.duration_sec
    } else {
        10.0
    };
    let fps = if acc.video_frames > 0 && acc.duration_sec > 0.05 {
        acc.video_frames as f32 / acc.duration_sec
    } else {
        30.0
    };
    let avg_gop = if acc.keyframes > 0 && acc.video_frames > 0 {
        (acc.video_frames / acc.keyframes).max(1)
    } else {
        0
    };
    let needs_proxy = acc.width >= 2560 || acc.height >= 1440 || avg_gop > 30;

    Ok(Mp4ProbeInfo {
        file_size_bytes: file_size,
        duration_sec: dur,
        width: acc.width,
        height: acc.height,
        total_frames: acc.video_frames,
        keyframes: acc.keyframes,
        fps,
        avg_gop,
        needs_proxy,
    })
}
