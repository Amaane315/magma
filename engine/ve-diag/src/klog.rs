use core::fmt::Write as _;
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const RING_CAP: usize = 512;
const MSG_CAP: usize = 168;
const MAX_STAGES: usize = 20;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum KLevel {
    Info = 0,
    Warn = 1,
    Err = 2,
    Crit = 3,
}

impl KLevel {
    pub fn tag(self) -> &'static str {
        match self {
            KLevel::Info => "INFO",
            KLevel::Warn => "WARN",
            KLevel::Err => "ERR ",
            KLevel::Crit => "CRIT",
        }
    }
}

pub struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for StackBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackBuf<N> {
    pub fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl<const N: usize> core::fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let rem = N.saturating_sub(self.len);
        let mut take = s.len().min(rem);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct KEntry {
    pub seq: u64,
    pub uptime_us: u64,
    pub level: KLevel,
    pub subsys: [u8; 8],
    pub comm: [u8; 10],
    pub tid: i32,
    pub cpu_id: i16,
    pub msg_len: u8,
    pub msg: [u8; MSG_CAP],
}

impl Default for KEntry {
    fn default() -> Self {
        Self {
            seq: 0,
            uptime_us: 0,
            level: KLevel::Info,
            subsys: *b"CORE    ",
            comm: *b"magma     ",
            tid: 0,
            cpu_id: -1,
            msg_len: 0,
            msg: [0u8; MSG_CAP],
        }
    }
}

#[derive(Clone, Copy)]
struct StageStat {
    name: [u8; 10],
    used: bool,
    count: u64,
    total_us: u64,
    max_us: u64,
    last_us: u64,
}

impl Default for StageStat {
    fn default() -> Self {
        Self {
            name: [b' '; 10],
            used: false,
            count: 0,
            total_us: 0,
            max_us: 0,
            last_us: 0,
        }
    }
}

struct KRing {
    entries: Box<[KEntry]>,
    write_seq: u64,
    clear_floor_seq: u64,
    warn_count: u64,
    err_count: u64,
    stages: [StageStat; MAX_STAGES],
}

static BOOT_TICKS: AtomicU64 = AtomicU64::new(0);
static LIVE_SEQ: AtomicU64 = AtomicU64::new(0);
static RING: std::sync::OnceLock<Mutex<KRing>> = std::sync::OnceLock::new();

thread_local! {
    static CACHED_THREAD: Cell<(i32, u16, [u8; 10])> = const { Cell::new((0, 0, *b"magma     ")) };
}

fn ring() -> &'static Mutex<KRing> {
    RING.get_or_init(|| {
        let _ = BOOT_TICKS.compare_exchange(0, read_ticks(), Ordering::Relaxed, Ordering::Relaxed);
        Mutex::new(KRing {
            entries: vec![KEntry::default(); RING_CAP].into_boxed_slice(),
            write_seq: 0,
            clear_floor_seq: 0,
            warn_count: 0,
            err_count: 0,
            stages: [StageStat::default(); MAX_STAGES],
        })
    })
}

pub fn init_boot_clock() {
    let _ = BOOT_TICKS.compare_exchange(0, read_ticks(), Ordering::Relaxed, Ordering::Relaxed);
    let _ = ring();
}

pub fn set_thread_name(name: &str) {
    let mut cbuf = [0u8; 16];
    let nb = name.as_bytes();
    let n = nb.len().min(15);
    cbuf[..n].copy_from_slice(&nb[..n]);
    unsafe {
        let _ = libc::prctl(libc::PR_SET_NAME, cbuf.as_ptr() as libc::c_ulong, 0, 0, 0);
    }
    let mut comm = [b' '; 10];
    let cn = nb.len().min(10);
    comm[..cn].copy_from_slice(&nb[..cn]);
    let tid = current_tid();
    CACHED_THREAD.with(|c| c.set((tid, 0, comm)));
}

pub fn uptime_us() -> u64 {
    let boot = BOOT_TICKS.load(Ordering::Relaxed);
    let now = read_ticks();
    ticks_to_ns(now.saturating_sub(boot)) / 1_000
}

pub fn live_seq() -> u64 {
    LIVE_SEQ.load(Ordering::Relaxed)
}

#[inline]
pub fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

#[inline]
fn current_cpu_id() -> i16 {
    #[cfg(target_os = "android")]
    unsafe {
        libc::sched_getcpu() as i16
    }
    #[cfg(not(target_os = "android"))]
    {
        -1
    }
}

fn read_comm_fixed() -> [u8; 10] {
    let mut out = [b' '; 10];
    unsafe {
        let fd = libc::syscall(
            libc::SYS_openat,
            libc::AT_FDCWD,
            c"/proc/self/comm".as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC,
            0,
        ) as libc::c_int;
        if fd >= 0 {
            let mut raw = [0u8; 24];
            let r = libc::syscall(libc::SYS_read, fd, raw.as_mut_ptr(), raw.len() - 1);
            libc::syscall(libc::SYS_close, fd);
            if r > 0 {
                let slice = &raw[..r as usize];
                let end = slice
                    .iter()
                    .position(|&b| b == b'\n' || b == 0)
                    .unwrap_or(slice.len());
                let take = end.min(10);
                out[..take].copy_from_slice(&slice[..take]);
            }
        }
    }
    out
}

fn current_thread_meta() -> (i32, [u8; 10]) {
    let tid = current_tid();
    CACHED_THREAD.with(|c| {
        let (ctid, cnt, comm) = c.get();
        if ctid == tid && cnt < 128 {
            c.set((ctid, cnt.saturating_add(1), comm));
            (tid, comm)
        } else {
            let fresh = read_comm_fixed();
            c.set((tid, 0, fresh));
            (tid, fresh)
        }
    })
}

pub fn record_stage_us(stage_name: &str, dt_us: u64) {
    let mut key = [b' '; 10];
    let sb = stage_name.as_bytes();
    let sl = sb.len().min(10);
    key[..sl].copy_from_slice(&sb[..sl]);

    if let Ok(mut g) = ring().lock() {
        for s in g.stages.iter_mut() {
            if s.used && s.name == key {
                s.count += 1;
                s.total_us = s.total_us.saturating_add(dt_us);
                if dt_us > s.max_us {
                    s.max_us = dt_us;
                }
                s.last_us = dt_us;
                return;
            }
        }
        for s in g.stages.iter_mut() {
            if !s.used {
                *s = StageStat {
                    name: key,
                    used: true,
                    count: 1,
                    total_us: dt_us,
                    max_us: dt_us,
                    last_us: dt_us,
                };
                return;
            }
        }
    }
}

pub fn format_stage_summary() -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("--- MAGMA KERNEL v9 KTRACE BOTTLENECK PROFILER ---\n");
    if let Ok(g) = ring().lock() {
        let mut active: Vec<StageStat> = g
            .stages
            .iter()
            .copied()
            .filter(|s| s.used && s.count > 0)
            .collect();
        if active.is_empty() {
            out.push_str("  (no media/proxy spans recorded yet)\n");
            return out;
        }
        active.sort_by(|a, b| b.total_us.cmp(&a.total_us));
        let grand_tot = active.iter().map(|s| s.total_us).sum::<u64>().max(1);

        if let Some(top) = active.first() {
            let nm = core::str::from_utf8(&top.name).unwrap_or("STAGE").trim();
            let pct = (top.total_us as f64 * 100.0) / grand_tot as f64;
            let _ = writeln!(
                out,
                "  TOP BOTTLENECK: {} ({:.1}% of {:.2}s tracked | max={:.2}ms)",
                nm,
                pct,
                grand_tot as f64 / 1e6,
                top.max_us as f64 / 1000.0
            );
        }

        for s in active {
            let nm = core::str::from_utf8(&s.name).unwrap_or("STAGE     ");
            let avg_ms = (s.total_us as f64 / s.count as f64) / 1000.0;
            let max_ms = s.max_us as f64 / 1000.0;
            let tot_s = s.total_us as f64 / 1_000_000.0;
            let pct = (s.total_us as f64 * 100.0) / grand_tot as f64;
            let _ = writeln!(
                out,
                "  {nm} | {:>4.1}% | n={:<5} avg={:>6.2}ms max={:>7.2}ms tot={:>5.2}s",
                pct, s.count, avg_ms, max_ms, tot_s
            );
        }
    }
    out
}

pub fn log(level: KLevel, subsys: &str, msg: &str) {
    let us = uptime_us();
    let cpu_id = current_cpu_id();
    let (tid, comm) = current_thread_meta();

    let mut sub = [b' '; 8];
    let sb = subsys.as_bytes();
    let slen = sb.len().min(8);
    sub[..slen].copy_from_slice(&sb[..slen]);

    let mut buf = [0u8; MSG_CAP];
    let mb = msg.as_bytes();
    let mut mlen = mb.len().min(MSG_CAP);
    while mlen > 0 && !msg.is_char_boundary(mlen) {
        mlen -= 1;
    }
    buf[..mlen].copy_from_slice(&mb[..mlen]);

    if let Ok(mut g) = ring().lock() {
        let seq = g.write_seq;
        g.write_seq = seq.wrapping_add(1);
        LIVE_SEQ.store(g.write_seq, Ordering::Relaxed);
        match level {
            KLevel::Warn => g.warn_count += 1,
            KLevel::Err | KLevel::Crit => g.err_count += 1,
            KLevel::Info => {}
        }
        let slot = (seq as usize) % RING_CAP;
        g.entries[slot] = KEntry {
            seq,
            uptime_us: us,
            level,
            subsys: sub,
            comm,
            tid,
            cpu_id,
            msg_len: mlen as u8,
            msg: buf,
        };
    }

    let secs = us / 1_000_000;
    let usecs = us % 1_000_000;
    let sub_s = core::str::from_utf8(&sub).unwrap_or("CORE    ");
    let comm_s = core::str::from_utf8(&comm).unwrap_or("magma").trim();
    let cpu = cpu_id.max(0);
    let mut line = StackBuf::<256>::new();
    let _ = write!(
        line,
        "[{secs:>5}.{usecs:06}] [{}] [{}] [C{cpu} {comm_s}:{tid}] {msg}",
        level.tag(),
        sub_s
    );
    crate::flight_disk::append_line(core::str::from_utf8(line.as_bytes()).unwrap_or(""));
    if level >= KLevel::Err || subsys == "RIFE" || subsys == "EXPORT" || subsys == "EXPORT-VK" {
        crate::flight_disk::flush();
    }
}

pub fn clear() {
    if let Ok(mut g) = ring().lock() {
        g.clear_floor_seq = g.write_seq;
        g.warn_count = 0;
        g.err_count = 0;
        g.stages = [StageStat::default(); MAX_STAGES];
        LIVE_SEQ.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn counts() -> (u64, u64, u64) {
    if let Ok(g) = ring().lock() {
        (g.write_seq, g.warn_count, g.err_count)
    } else {
        (0, 0, 0)
    }
}

pub fn format_console(min_level: KLevel, max_lines: usize) -> String {
    let mut out = String::with_capacity(8192);
    if let Ok(g) = ring().lock() {
        let total = g.write_seq;
        let oldest = total.saturating_sub(RING_CAP as u64).max(g.clear_floor_seq);
        let mut collected: Vec<KEntry> = Vec::with_capacity(max_lines.min(RING_CAP));

        for seq in (oldest..total).rev() {
            let e = g.entries[(seq as usize) % RING_CAP];
            if e.level >= min_level {
                collected.push(e);
                if collected.len() >= max_lines {
                    break;
                }
            }
        }
        collected.reverse();

        for e in collected {
            let secs = e.uptime_us / 1_000_000;
            let usecs = e.uptime_us % 1_000_000;
            let sub = core::str::from_utf8(&e.subsys).unwrap_or("CORE    ");
            let comm = core::str::from_utf8(&e.comm).unwrap_or("magma     ").trim();
            let msg = core::str::from_utf8(&e.msg[..e.msg_len as usize]).unwrap_or("");
            let cpu = if e.cpu_id >= 0 { e.cpu_id } else { 0 };
            let _ = writeln!(
                out,
                "[{secs:>5}.{usecs:06}] [{}] [{}] [C{cpu} {comm}:{}] {msg}",
                e.level.tag(),
                sub,
                e.tid
            );
        }
    }
    out
}

pub fn snapshot_last_raw(max_entries: usize) -> Vec<String> {
    let mut res = Vec::new();
    if let Ok(g) = ring().lock() {
        let total = g.write_seq;
        let oldest = total.saturating_sub(max_entries.min(RING_CAP) as u64);
        for seq in oldest..total {
            let e = g.entries[(seq as usize) % RING_CAP];
            let secs = e.uptime_us / 1_000_000;
            let usecs = e.uptime_us % 1_000_000;
            let sub = core::str::from_utf8(&e.subsys).unwrap_or("CORE    ");
            let comm = core::str::from_utf8(&e.comm).unwrap_or("magma").trim();
            let msg = core::str::from_utf8(&e.msg[..e.msg_len as usize]).unwrap_or("");
            res.push(format!(
                "[{secs:>5}.{usecs:06}] [{}] [{}] [C{} {comm}:{}] {msg}",
                e.level.tag(),
                sub,
                e.cpu_id.max(0),
                e.tid
            ));
        }
    }
    res
}

#[derive(Clone, Copy)]
pub struct ExportAudit {
    pub valid: bool,
    pub target_fps: u32,
    pub model_tag: [u8; 16],
    pub real_frames: u64,
    pub rife_frames: u64,
    pub dup_frames: u64,
    pub static_skips: u64,
    pub cut_skips: u64,
    pub luma_samples: u64,
    pub sum_luma_jump: f64,
    pub max_luma_jump: f32,
    pub start_priv_mb: f32,
    pub peak_priv_mb: f32,
    pub end_priv_mb: f32,
    pub start_swap_mb: f32,
    pub end_swap_mb: f32,
    pub start_fds: u32,
    pub peak_fds: u32,
    pub end_fds: u32,
    pub total_fps: f32,
}

impl Default for ExportAudit {
    fn default() -> Self {
        Self {
            valid: false,
            target_fps: 0,
            model_tag: *b"NONE            ",
            real_frames: 0,
            rife_frames: 0,
            dup_frames: 0,
            static_skips: 0,
            cut_skips: 0,
            luma_samples: 0,
            sum_luma_jump: 0.0,
            max_luma_jump: 0.0,
            start_priv_mb: 0.0,
            peak_priv_mb: 0.0,
            end_priv_mb: 0.0,
            start_swap_mb: 0.0,
            end_swap_mb: 0.0,
            start_fds: 0,
            peak_fds: 0,
            end_fds: 0,
            total_fps: 0.0,
        }
    }
}

static EXPORT_AUDIT: std::sync::OnceLock<Mutex<ExportAudit>> = std::sync::OnceLock::new();

fn export_audit_lock() -> &'static Mutex<ExportAudit> {
    EXPORT_AUDIT.get_or_init(|| Mutex::new(ExportAudit::default()))
}

pub fn export_audit_begin(target_fps: u32, model_tag: &str, priv_mb: f32, swap_mb: f32, fds: u32) {
    let mut tag = [b' '; 16];
    let tb = model_tag.as_bytes();
    let tl = tb.len().min(16);
    tag[..tl].copy_from_slice(&tb[..tl]);
    if let Ok(mut g) = export_audit_lock().lock() {
        *g = ExportAudit {
            valid: true,
            target_fps,
            model_tag: tag,
            start_priv_mb: priv_mb,
            peak_priv_mb: priv_mb,
            end_priv_mb: priv_mb,
            start_swap_mb: swap_mb,
            end_swap_mb: swap_mb,
            start_fds: fds,
            peak_fds: fds,
            end_fds: fds,
            ..ExportAudit::default()
        };
    }
}

/// kind: 0=real, 1=rife, 2=dup, 3=static_skip, 4=cut_skip
pub fn export_audit_frame(kind: u8, luma_jump: f32) {
    if let Ok(mut g) = export_audit_lock().lock() {
        match kind {
            0 => g.real_frames += 1,
            1 => g.rife_frames += 1,
            2 => g.dup_frames += 1,
            3 => g.static_skips += 1,
            _ => g.cut_skips += 1,
        }
        if luma_jump >= 0.0 {
            g.luma_samples += 1;
            g.sum_luma_jump += luma_jump as f64;
            if luma_jump > g.max_luma_jump {
                g.max_luma_jump = luma_jump;
            }
        }
    }
}

pub fn export_audit_sample_mem(priv_mb: f32, fds: u32) {
    if let Ok(mut g) = export_audit_lock().lock() {
        if priv_mb > g.peak_priv_mb {
            g.peak_priv_mb = priv_mb;
        }
        if fds > g.peak_fds {
            g.peak_fds = fds;
        }
    }
}

pub fn export_audit_finish(total_fps: f32, end_priv_mb: f32, end_swap_mb: f32, end_fds: u32) -> String {
    if let Ok(mut g) = export_audit_lock().lock() {
        g.total_fps = total_fps;
        g.end_priv_mb = end_priv_mb;
        g.end_swap_mb = end_swap_mb;
        g.end_fds = end_fds;
        if end_priv_mb > g.peak_priv_mb {
            g.peak_priv_mb = end_priv_mb;
        }
        if end_fds > g.peak_fds {
            g.peak_fds = end_fds;
        }
        let d_priv = g.end_priv_mb - g.start_priv_mb;
        let d_swp = g.end_swap_mb - g.start_swap_mb;
        let d_fd = g.end_fds as i64 - g.start_fds as i64;
        let avg_lj = if g.luma_samples > 0 {
            g.sum_luma_jump / g.luma_samples as f64
        } else {
            0.0
        };
        let mtag = core::str::from_utf8(&g.model_tag).unwrap_or("NONE").trim();
        return format!(
            "V9-AUDIT [{mtag} @{}fps | {:.2}fps] real={} rife={} dup={} stat={} cut={} | LumaJump avg={:.2} max={:.2} | Priv {:.1}->{:.1}(pk {:.1})MB ({:+.1}) Swp {:+.1}MB FD {}->{}(pk {}, {:+})",
            g.target_fps,
            g.total_fps,
            g.real_frames,
            g.rife_frames,
            g.dup_frames,
            g.static_skips,
            g.cut_skips,
            avg_lj,
            g.max_luma_jump,
            g.start_priv_mb,
            g.end_priv_mb,
            g.peak_priv_mb,
            d_priv,
            d_swp,
            g.start_fds,
            g.end_fds,
            g.peak_fds,
            d_fd
        );
    }
    String::new()
}

pub fn format_export_audit() -> String {
    if let Ok(g) = export_audit_lock().lock() {
        if !g.valid {
            return "--- MAGMA KERNEL v9 EXPORT / FLICKER / LEAK AUDIT ---
  (no export recorded yet)
".to_string();
        }
        let mtag = core::str::from_utf8(&g.model_tag).unwrap_or("NONE").trim();
        let avg_lj = if g.luma_samples > 0 {
            g.sum_luma_jump / g.luma_samples as f64
        } else {
            0.0
        };
        let d_priv = g.end_priv_mb - g.start_priv_mb;
        let d_swp = g.end_swap_mb - g.start_swap_mb;
        let d_fd = g.end_fds as i64 - g.start_fds as i64;
        let leak_flag = if d_priv > 25.0 || d_fd > 30 {
            "WARN:RESIDUAL_LEAK"
        } else {
            "OK:CLEAN"
        };
        let dup_flag = if g.dup_frames > 2 {
            "WARN:STUTTER_DUPS"
        } else {
            "OK:SMOOTH"
        };
        return format!(
            "--- MAGMA KERNEL v9 EXPORT / FLICKER / LEAK AUDIT ---
               Model={mtag} Target={}fps Speed={:.2}fps | Frames: real={} rife={} dup={} stat={} cut={} [{dup_flag}]
               Temporal Luma Jump: avg={:.2} max={:.2} (samples={})
               Memory Delta: Priv {:.1} -> {:.1}MB (peak {:.1}MB, delta {:+.1}MB) | Swap {:.1} -> {:.1}MB ({:+.1}MB)
               FD Delta    : {} -> {} (peak {}, delta {:+}) | Status: [{leak_flag}]
",
            g.target_fps,
            g.total_fps,
            g.real_frames,
            g.rife_frames,
            g.dup_frames,
            g.static_skips,
            g.cut_skips,
            avg_lj,
            g.max_luma_jump,
            g.luma_samples,
            g.start_priv_mb,
            g.end_priv_mb,
            g.peak_priv_mb,
            d_priv,
            g.start_swap_mb,
            g.end_swap_mb,
            d_swp,
            g.start_fds,
            g.end_fds,
            g.peak_fds,
            d_fd
        );
    }
    String::new()
}
