use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use ve_hal::timer::{read_ticks, ticks_to_ns};

const RING_CAP: usize = 512;
const MSG_CAP: usize = 168;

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

#[derive(Clone, Copy)]
pub struct KEntry {
    pub seq: u64,
    pub uptime_us: u64,
    pub level: KLevel,
    pub subsys: [u8; 8],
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
            cpu_id: -1,
            msg_len: 0,
            msg: [0u8; MSG_CAP],
        }
    }
}

struct KRing {
    entries: Box<[KEntry]>,
    write_seq: u64,
    clear_floor_seq: u64,
    warn_count: u64,
    err_count: u64,
}

static BOOT_TICKS: AtomicU64 = AtomicU64::new(0);
static LIVE_SEQ: AtomicU64 = AtomicU64::new(0);
static RING: std::sync::OnceLock<Mutex<KRing>> = std::sync::OnceLock::new();

fn ring() -> &'static Mutex<KRing> {
    RING.get_or_init(|| {
        let _ = BOOT_TICKS.compare_exchange(0, read_ticks(), Ordering::Relaxed, Ordering::Relaxed);
        Mutex::new(KRing {
            entries: vec![KEntry::default(); RING_CAP].into_boxed_slice(),
            write_seq: 0,
            clear_floor_seq: 0,
            warn_count: 0,
            err_count: 0,
        })
    })
}

pub fn init_boot_clock() {
    let _ = BOOT_TICKS.compare_exchange(0, read_ticks(), Ordering::Relaxed, Ordering::Relaxed);
    let _ = ring();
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

pub fn log(level: KLevel, subsys: &str, msg: &str) {
    let us = uptime_us();
    let cpu_id = current_cpu_id();
    let mut sub = [b' '; 8];
    let sb = subsys.as_bytes();
    let slen = sb.len().min(8);
    sub[..slen].copy_from_slice(&sb[..slen]);

    let mut buf = [0u8; MSG_CAP];
    let mb = msg.as_bytes();
    let mlen = mb.len().min(MSG_CAP);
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
            cpu_id,
            msg_len: mlen as u8,
            msg: buf,
        };
    }
}

pub fn clear() {
    if let Ok(mut g) = ring().lock() {
        g.clear_floor_seq = g.write_seq;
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
            let msg = core::str::from_utf8(&e.msg[..e.msg_len as usize]).unwrap_or("");
            let cpu = if e.cpu_id >= 0 { e.cpu_id } else { 0 };
            out.push_str(&format!(
                "[{secs:>5}.{usecs:06}] [{}] [{}] [C{cpu}] {msg}\n",
                e.level.tag(),
                sub
            ));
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
            let msg = core::str::from_utf8(&e.msg[..e.msg_len as usize]).unwrap_or("");
            res.push(format!(
                "[{secs:>5}.{usecs:06}] [{}] [{}] [C{}] {msg}",
                e.level.tag(),
                sub,
                e.cpu_id.max(0)
            ));
        }
    }
    res
}
