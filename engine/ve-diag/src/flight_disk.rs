use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

const MAX_LOG_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB hard cap on disk (zero unbounded growth)

struct DiskRecorder {
    tmp_dir: PathBuf,
    log_path: PathBuf,
    prev_path: PathBuf,
    writer: Option<BufWriter<File>>,
    bytes_written: u64,
    lines_since_flush: u32,
}

impl DiskRecorder {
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
}

static REC: OnceLock<Mutex<DiskRecorder>> = OnceLock::new();

pub fn init_dir(cache_dir: &str) {
    let tmp_dir = PathBuf::from(cache_dir).join("magma_tmp");
    let _ = fs::create_dir_all(&tmp_dir);
    let log_path = tmp_dir.join("ktrace_session.log");
    let prev_path = tmp_dir.join("ktrace_prev.log");
    let _ = REC.get_or_init(|| {
        // Start each app boot with a fresh session file; keep previous boot in ktrace_prev.log
        if log_path.exists() {
            let _ = fs::remove_file(&prev_path);
            let _ = fs::rename(&log_path, &prev_path);
        }
        let (writer, bytes_written) = DiskRecorder::open_writer(&log_path);
        Mutex::new(DiskRecorder {
            tmp_dir,
            log_path,
            prev_path,
            writer,
            bytes_written,
            lines_since_flush: 0,
        })
    });
}

pub fn append_line(line: &str) {
    if let Some(m) = REC.get() {
        if let Ok(mut g) = m.lock() {
            g.write_line(line);
        }
    }
}

pub fn flush() {
    if let Some(m) = REC.get() {
        if let Ok(mut g) = m.lock() {
            g.flush_now();
        }
    }
}

pub fn log_path() -> Option<PathBuf> {
    REC.get()
        .and_then(|m| m.lock().ok().map(|g| g.log_path.clone()))
}

pub fn tmp_dir() -> Option<PathBuf> {
    REC.get()
        .and_then(|m| m.lock().ok().map(|g| g.tmp_dir.clone()))
}

pub fn read_filtered_tail(filter: impl Fn(&str) -> bool, max_lines: usize) -> Vec<String> {
    flush();
    let Some(path) = log_path() else {
        return Vec::new();
    };
    let Ok(f) = File::open(&path) else {
        return Vec::new();
    };
    let mut ring: std::collections::VecDeque<String> = std::collections::VecDeque::with_capacity(max_lines + 1);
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
    let mut removed = 0u32;
    let mut freed: u64 = 0;
    if let Some(m) = REC.get() {
        if let Ok(mut g) = m.lock() {
            g.flush_now();
            g.writer = None;
            if let Ok(rd) = fs::read_dir(&g.tmp_dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".log") || name.ends_with(".pkt") || name.ends_with(".tmp") {
                        let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                        if fs::remove_file(&p).is_ok() {
                            removed += 1;
                            freed += sz;
                        }
                    }
                }
            }
            let (w, sz) = DiskRecorder::open_writer(&g.log_path);
            g.writer = w;
            g.bytes_written = sz;
        }
    }
    format!(
        "Cleaned {} temp/log files ({:.2} MB freed). Active session log reset.",
        removed,
        freed as f64 / (1024.0 * 1024.0)
    )
}
