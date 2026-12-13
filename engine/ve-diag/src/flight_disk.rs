use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, mpsc};

const MAX_LOG_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB hard cap on disk
const CHANNEL_CAP: usize = 1024;

enum DiskMsg {
    Line(String),
    Flush(mpsc::SyncSender<()>),
    Wipe {
        include_proxies: bool,
        reply: mpsc::SyncSender<String>,
    },
}

struct DiskHandle {
    tmp_dir: PathBuf,
    log_path: PathBuf,
    tx: mpsc::SyncSender<DiskMsg>,
}

struct DiskWorker {
    tmp_dir: PathBuf,
    log_path: PathBuf,
    prev_path: PathBuf,
    writer: Option<BufWriter<File>>,
    bytes_written: u64,
    lines_since_flush: u32,
}

impl DiskWorker {
    fn open_writer(log_path: &PathBuf) -> (Option<BufWriter<File>>, u64) {
        let cur_sz = fs::metadata(log_path).map(|m| m.len()).unwrap_or(0);
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .ok();
        (f.map(|file| BufWriter::with_capacity(16 * 1024, file)), cur_sz)
    }

    fn rotate_if_needed(&mut self) {
        if self.bytes_written < MAX_LOG_BYTES {
            return;
        }
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
        let _ = fs::remove_file(&self.prev_path);
        let _ = fs::rename(&self.log_path, &self.prev_path);
        let (w, sz) = Self::open_writer(&self.log_path);
        self.writer = w;
        self.bytes_written = sz;
    }

    fn write_line(&mut self, line: &str) {
        self.rotate_if_needed();
        if self.writer.is_none() {
            let (w, sz) = Self::open_writer(&self.log_path);
            self.writer = w;
            self.bytes_written = sz;
        }
        if let Some(ref mut w) = self.writer {
            if w.write_all(line.as_bytes()).is_ok() && w.write_all(b"\n").is_ok() {
                self.bytes_written = self.bytes_written.saturating_add(line.len() as u64 + 1);
                self.lines_since_flush += 1;
                if self.lines_since_flush >= 32 {
                    let _ = w.flush();
                    self.lines_since_flush = 0;
                }
            }
        }
    }

    fn flush_now(&mut self) {
        if let Some(ref mut w) = self.writer {
            let _ = w.flush();
            self.lines_since_flush = 0;
        }
    }

    fn wipe(&mut self, include_proxies: bool) -> String {
        self.flush_now();
        self.writer = None;
        let mut removed = 0u32;
        let mut freed: u64 = 0;
        if let Ok(rd) = fs::read_dir(&self.tmp_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                let is_temp = name.ends_with(".log")
                    || name.ends_with(".pkt")
                    || name.ends_with(".tmp")
                    || name.ends_with(".bin");
                let is_proxy = include_proxies && name.ends_with(".mp4");
                if is_temp || is_proxy {
                    let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(&p).is_ok() {
                        removed += 1;
                        freed += sz;
                    }
                }
            }
        }
        let (w, sz) = Self::open_writer(&self.log_path);
        self.writer = w;
        self.bytes_written = sz;
        self.lines_since_flush = 0;
        if include_proxies {
            format!(
                "Purged {} files incl. proxies ({:.2} MB freed). Session log reset.",
                removed,
                freed as f64 / (1024.0 * 1024.0)
            )
        } else {
            format!(
                "Cleaned {} temp/log files ({:.2} MB freed). Active session log reset.",
                removed,
                freed as f64 / (1024.0 * 1024.0)
            )
        }
    }
}

static HANDLE: OnceLock<DiskHandle> = OnceLock::new();
static DROPPED_LINES: AtomicU64 = AtomicU64::new(0);

pub fn init_dir(cache_dir: &str) {
    let tmp_dir = PathBuf::from(cache_dir).join("magma_tmp");
    let _ = fs::create_dir_all(&tmp_dir);
    let log_path = tmp_dir.join("ktrace_session.log");
    let prev_path = tmp_dir.join("ktrace_prev.log");

    let _ = HANDLE.get_or_init(|| {
        if log_path.exists() {
            let _ = fs::remove_file(&prev_path);
            let _ = fs::rename(&log_path, &prev_path);
        }
        let (tx, rx) = mpsc::sync_channel::<DiskMsg>(CHANNEL_CAP);
        let w_tmp = tmp_dir.clone();
        let w_log = log_path.clone();
        let w_prev = prev_path.clone();
        std::thread::spawn(move || {
            crate::klog::set_thread_name("magma-log");
            let _ = ve_hal::cpu::pin_little_cluster();
            let (writer, bytes_written) = DiskWorker::open_writer(&w_log);
            let mut worker = DiskWorker {
                tmp_dir: w_tmp,
                log_path: w_log,
                prev_path: w_prev,
                writer,
                bytes_written,
                lines_since_flush: 0,
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    DiskMsg::Line(line) => worker.write_line(&line),
                    DiskMsg::Flush(ack) => {
                        worker.flush_now();
                        let _ = ack.send(());
                    }
                    DiskMsg::Wipe { include_proxies, reply } => {
                        let res = worker.wipe(include_proxies);
                        let _ = reply.send(res);
                    }
                }
            }
        });
        DiskHandle {
            tmp_dir,
            log_path,
            tx,
        }
    });
}

/// 100% Non-Blocking: NEVER stalls magma-vk VSync thread on UFS/eMMC disk I/O!
pub fn append_line(line: &str) {
    if let Some(h) = HANDLE.get() {
        if h.tx.try_send(DiskMsg::Line(line.to_owned())).is_err() {
            DROPPED_LINES.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub fn dropped_lines() -> u64 {
    DROPPED_LINES.load(Ordering::Relaxed)
}

pub fn flush() {
    if let Some(h) = HANDLE.get() {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if h.tx.send(DiskMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(std::time::Duration::from_millis(500));
        }
    }
}

pub fn log_path() -> Option<PathBuf> {
    HANDLE.get().map(|h| h.log_path.clone())
}

pub fn tmp_dir() -> Option<PathBuf> {
    HANDLE.get().map(|h| h.tmp_dir.clone())
}

pub fn read_filtered_tail(filter: impl Fn(&str) -> bool, max_lines: usize) -> Vec<String> {
    flush();
    let Some(path) = log_path() else {
        return Vec::new();
    };
    let Ok(f) = File::open(&path) else {
        return Vec::new();
    };
    let mut ring: std::collections::VecDeque<String> =
        std::collections::VecDeque::with_capacity(max_lines + 1);
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if filter(&line) {
            if ring.len() >= max_lines {
                ring.pop_front();
            }
            ring.push_back(line);
        }
    }
    ring.into_iter().collect()
}

pub fn list_tmp_files() -> String {
    flush();
    let Some(dir) = tmp_dir() else {
        return "tmp_dir not initialized".to_string();
    };
    let mut out = format!("DIR: {}\n", dir.display());
    let mut total: u64 = 0;
    if let Ok(rd) = fs::read_dir(&dir) {
        let mut items: Vec<(String, u64)> = rd
            .flatten()
            .filter_map(|e| {
                let sz = e.metadata().ok()?.len();
                Some((e.file_name().to_string_lossy().into_owned(), sz))
            })
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        for (nm, sz) in items {
            total += sz;
            out.push_str(&format!("  {:>8.1} KB  {}\n", sz as f64 / 1024.0, nm));
        }
    }
    out.push_str(&format!("TOTAL: {:.2} MB\n", total as f64 / (1024.0 * 1024.0)));
    out
}

pub fn wipe_tmp_logs_and_stale() -> String {
    let Some(h) = HANDLE.get() else {
        return "tmp_dir not initialized".to_string();
    };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if h.tx
        .send(DiskMsg::Wipe {
            include_proxies: false,
            reply: reply_tx,
        })
        .is_ok()
    {
        return reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| "Clean timed out".to_string());
    }
    "Clean request failed".to_string()
}

pub fn wipe_all_tmp() -> String {
    let Some(h) = HANDLE.get() else {
        return "tmp_dir not initialized".to_string();
    };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if h.tx
        .send(DiskMsg::Wipe {
            include_proxies: true,
            reply: reply_tx,
        })
        .is_ok()
    {
        return reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| "Purge timed out".to_string());
    }
    "Purge request failed".to_string()
}
