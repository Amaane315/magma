use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, mpsc};

const MAX_CHUNK_BYTES: u64 = 180 * 1024; // Strictly < 200 KB per uploadable chunk!
const MAX_CHUNKS: u32 = 40;              // Cap total session log footprint (~7.2 MB)
const CHANNEL_CAP: usize = 1024;

enum DiskMsg {
    Line(String),
    Flush(mpsc::SyncSender<()>),
    WriteSummary {
        text: String,
        reply: mpsc::SyncSender<String>,
    },
    Wipe {
        include_proxies: bool,
        reply: mpsc::SyncSender<String>,
    },
}

struct DiskHandle {
    tmp_dir: PathBuf,
    log_dir: PathBuf,
    tx: mpsc::SyncSender<DiskMsg>,
}

struct DiskWorker {
    tmp_dir: PathBuf,
    log_dir: PathBuf,
    chunk_idx: u32,
    writer: Option<BufWriter<File>>,
    bytes_in_chunk: u64,
    lines_since_flush: u32,
}

impl DiskWorker {
    fn chunk_path(&self, idx: u32) -> PathBuf {
        self.log_dir.join(format!("magma_p{:02}.txt", idx))
    }

    fn open_chunk(&mut self, idx: u32, is_continuation: bool) {
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
        let _ = fs::create_dir_all(&self.log_dir);
        self.chunk_idx = idx;
        let path = self.chunk_path(idx);
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&path)
            .ok();
        self.writer = f.map(|file| BufWriter::with_capacity(16 * 1024, file));
        self.bytes_in_chunk = 0;
        self.lines_since_flush = 0;
        let hdr = if is_continuation {
            format!("=== TENSOMIC MAGMA FLIGHT LOG PART {:02} (AUTO-SPLIT <200KB) ===\n", idx)
        } else {
            "=== TENSOMIC MAGMA FLIGHT LOG PART 01 (FRESH BOOT | AUTO-SPLIT <200KB) ===\n".to_string()
        };
        if let Some(ref mut w) = self.writer {
            if w.write_all(hdr.as_bytes()).is_ok() {
                self.bytes_in_chunk = hdr.len() as u64;
                let _ = w.flush();
            }
        }
    }

    fn write_line(&mut self, line: &str) {
        let add_len = line.len() as u64 + 1;
        if self.writer.is_none() {
            self.open_chunk(self.chunk_idx.max(1), self.chunk_idx > 1);
        } else if self.bytes_in_chunk + add_len > MAX_CHUNK_BYTES {
            let next_idx = if self.chunk_idx >= MAX_CHUNKS { 1 } else { self.chunk_idx + 1 };
            self.open_chunk(next_idx, true);
        }
        if let Some(ref mut w) = self.writer {
            if w.write_all(line.as_bytes()).is_ok() && w.write_all(b"\n").is_ok() {
                self.bytes_in_chunk = self.bytes_in_chunk.saturating_add(add_len);
                self.lines_since_flush += 1;
                if self.lines_since_flush >= 24 {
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

    fn clean_stale_on_boot(tmp_dir: &PathBuf, log_dir: &PathBuf) -> (u32, u64) {
        let mut removed = 0u32;
        let mut freed = 0u64;
        if let Ok(rd) = fs::read_dir(log_dir) {
            for e in rd.flatten() {
                let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                if fs::remove_file(e.path()).is_ok() {
                    removed += 1;
                    freed += sz;
                }
            }
        }
        // Clean old logs/temps/orphaned exports in magma_tmp (NEVER touch persistent pxy60_*.mp4!)
        if let Ok(rd) = fs::read_dir(tmp_dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let is_junk = name.ends_with(".log")
                    || name.ends_with(".pkt")
                    || name.ends_with(".tmp")
                    || name.ends_with(".bin")
                    || name == "export_active.mp4"
                    || name.ends_with(".part0.mp4");
                if is_junk {
                    let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(e.path()).is_ok() {
                        removed += 1;
                        freed += sz;
                    }
                }
            }
        }
        (removed, freed)
    }

    fn wipe(&mut self, include_proxies: bool) -> String {
        self.flush_now();
        self.writer = None;
        let (mut removed, mut freed) = Self::clean_stale_on_boot(&self.tmp_dir, &self.log_dir);
        if include_proxies {
            if let Ok(rd) = fs::read_dir(&self.tmp_dir) {
                for e in rd.flatten() {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".mp4") {
                        let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                        if fs::remove_file(e.path()).is_ok() {
                            removed += 1;
                            freed += sz;
                        }
                    }
                }
            }
        }
        self.open_chunk(1, false);
        if include_proxies {
            format!(
                "Purged {} files incl. proxies ({:.2} MB freed). Fresh Part 01 started.",
                removed,
                freed as f64 / (1024.0 * 1024.0)
            )
        } else {
            format!(
                "Cleaned {} old log/tmp files ({:.2} MB freed). Fresh Part 01 started.",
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
    let log_dir = tmp_dir.join("session_logs");
    let _ = fs::create_dir_all(&log_dir);

    let _ = HANDLE.get_or_init(|| {
        let (removed, freed) = DiskWorker::clean_stale_on_boot(&tmp_dir, &log_dir);
        let (tx, rx) = mpsc::sync_channel::<DiskMsg>(CHANNEL_CAP);
        let w_tmp = tmp_dir.clone();
        let w_log = log_dir.clone();
        std::thread::spawn(move || {
            crate::klog::set_thread_name("magma-log");
            let _ = ve_hal::cpu::pin_little_cluster();
            let mut worker = DiskWorker {
                tmp_dir: w_tmp,
                log_dir: w_log,
                chunk_idx: 1,
                writer: None,
                bytes_in_chunk: 0,
                lines_since_flush: 0,
            };
            worker.open_chunk(1, false);
            worker.write_line(&format!(
                "[BOOT-CLEAN] Removed {removed} stale files ({:.1} KB freed; cached pxy60_*.mp4 preserved)",
                freed as f64 / 1024.0
            ));
            worker.flush_now();

            while let Ok(msg) = rx.recv() {
                match msg {
                    DiskMsg::Line(line) => worker.write_line(&line),
                    DiskMsg::Flush(ack) => {
                        worker.flush_now();
                        let _ = ack.send(());
                    }
                    DiskMsg::WriteSummary { text, reply } => {
                        worker.flush_now();
                        let sp = worker.log_dir.join("magma_summary.txt");
                        let cap = (180 * 1024).min(text.len());
                        let mut end = cap;
                        while end > 0 && !text.is_char_boundary(end) {
                            end -= 1;
                        }
                        let ok = fs::write(&sp, &text[..end]).is_ok();
                        let msg = if ok {
                            format!("Saved magma_summary.txt ({:.1}KB)", end as f64 / 1024.0)
                        } else {
                            "Failed writing magma_summary.txt".to_string()
                        };
                        let _ = reply.send(msg);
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
            log_dir,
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

pub fn write_summary_file(text: String) -> String {
    let Some(h) = HANDLE.get() else {
        return "log_dir not initialized".to_string();
    };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if h.tx.send(DiskMsg::WriteSummary { text, reply: reply_tx }).is_ok() {
        return reply_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| "Summary save timed out".to_string());
    }
    "Summary request failed".to_string()
}

pub fn log_dir() -> Option<PathBuf> {
    HANDLE.get().map(|h| h.log_dir.clone())
}

pub fn tmp_dir() -> Option<PathBuf> {
    HANDLE.get().map(|h| h.tmp_dir.clone())
}

fn sorted_chunk_paths() -> Vec<PathBuf> {
    let Some(dir) = log_dir() else {
        return Vec::new();
    };
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut parts: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("magma_p") && n.ends_with(".txt"))
        })
        .collect();
    parts.sort();
    parts
}

pub fn read_filtered_tail(filter: impl Fn(&str) -> bool, max_lines: usize) -> Vec<String> {
    flush();
    let mut ring: std::collections::VecDeque<String> =
        std::collections::VecDeque::with_capacity(max_lines + 1);
    for path in sorted_chunk_paths() {
        if let Ok(f) = File::open(&path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if filter(&line) {
                    if ring.len() >= max_lines {
                        ring.pop_front();
                    }
                    ring.push_back(line);
                }
            }
        }
    }
    ring.into_iter().collect()
}

pub fn list_tmp_files() -> String {
    flush();
    let Some(dir) = tmp_dir() else {
        return "tmp_dir not initialized".to_string();
    };
    let mut out = format!("TMP DIR: {}\n", dir.display());
    let mut total: u64 = 0;
    if let Ok(rd) = fs::read_dir(&dir) {
        let mut items: Vec<(String, u64)> = rd
            .flatten()
            .filter_map(|e| {
                let md = e.metadata().ok()?;
                if md.is_dir() { return None; }
                Some((e.file_name().to_string_lossy().into_owned(), md.len()))
            })
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        for (nm, sz) in items {
            total += sz;
            out.push_str(&format!("  {:>8.1} KB  {}\n", sz as f64 / 1024.0, nm));
        }
    }
    if let Some(ldir) = log_dir() {
        out.push_str("SESSION LOG CHUNKS (auto-mirrored -> Download/MagmaLogs/):\n");
        if let Ok(rd) = fs::read_dir(&ldir) {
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
                out.push_str(&format!("  {:>8.1} KB  session_logs/{}\n", sz as f64 / 1024.0, nm));
            }
        }
    }
    out.push_str(&format!(
        "TOTAL: {:.2} MB | DroppedLogLines: {}\n",
        total as f64 / (1024.0 * 1024.0),
        dropped_lines()
    ));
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
