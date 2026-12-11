use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use ve_hal::adpf::{AdpfSession, current_tid};
use ve_hal::cpu::{CoreTier, CpuTopology, bench_neon_fma, pin_current_thread};
use ve_hal::timer::{read_ticks, ticks_to_ns};

pub struct CoreRunResult {
    pub core_id: usize,
    pub tiles_done: u64,
    pub elapsed_ns: u64,
}

pub struct SchedBenchReport {
    pub total_iters: u64,
    pub single_big_ns: u64,
    pub all_core_wall_ns: u64,
    pub speedup: f64,
    pub min_core_ns: u64,
    pub max_core_ns: u64,
    pub skew_ns: u64,
    pub adpf_workers: bool,
    pub per_core: Vec<CoreRunResult>,
}

struct JobControl {
    epoch: u64,
    shutdown: bool,
    total_tiles: u64,
    iters_per_tile: u64,
}

struct PoolShared {
    job_mu: Mutex<JobControl>,
    job_cv: Condvar,
    next_tile: AtomicU64,
    done_count: AtomicUsize,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    num_workers: usize,
    core_elapsed_ns: Vec<AtomicU64>,
    core_tiles_done: Vec<AtomicU64>,
}

pub struct PersistentWorkerPool {
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
    core_ids: Vec<usize>,
    fastest_core_id: usize,
    _adpf: Option<AdpfSession>,
    _workers: Vec<JoinHandle<()>>,
}

impl PersistentWorkerPool {
    pub fn spawn(topo: &CpuTopology) -> Self {
        let n = topo.cores.len().max(1);
        let core_ids: Vec<usize> = topo.cores.iter().map(|c| c.id).collect();
        let mut core_elapsed_ns = Vec::with_capacity(n);
        let mut core_tiles_done = Vec::with_capacity(n);
        for _ in 0..n {
            core_elapsed_ns.push(AtomicU64::new(0));
            core_tiles_done.push(AtomicU64::new(0));
        }

        let shared = Arc::new(PoolShared {
            job_mu: Mutex::new(JobControl {
                epoch: 0,
                shutdown: false,
                total_tiles: 0,
                iters_per_tile: 0,
            }),
            job_cv: Condvar::new(),
            next_tile: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            num_workers: n,
            core_elapsed_ns,
            core_tiles_done,
        });

        let tids_mu = Arc::new(Mutex::new(Vec::with_capacity(n)));
        let ready_cv = Arc::new(Condvar::new());
        let mut workers = Vec::with_capacity(n);

        for (slot, c) in topo.cores.iter().enumerate() {
            let core_id = c.id;
            let is_big = matches!(c.tier, CoreTier::Big | CoreTier::Mid);
            let sh = Arc::clone(&shared);
            let tm = Arc::clone(&tids_mu);
            let rcv = Arc::clone(&ready_cv);

            workers.push(std::thread::spawn(move || {
                let _ = pin_current_thread(core_id);
                let tid = current_tid();
                {
                    if let Ok(mut g) = tm.lock() {
                        g.push(tid);
                        if g.len() == sh.num_workers {
                            rcv.notify_one();
                        }
                    }
                }

                let mut local_epoch = 0u64;
                loop {
                    let (total_tiles, iters_per_tile) = {
                        let mut g = sh.job_mu.lock().unwrap();
                        while g.epoch == local_epoch && !g.shutdown {
                            g = sh.job_cv.wait(g).unwrap();
                        }
                        if g.shutdown {
                            break;
                        }
                        local_epoch = g.epoch;
                        (g.total_tiles, g.iters_per_tile)
                    };

                    let t0 = read_ticks();
                    let mut tiles_done = 0u64;
                    loop {
                        let cur = sh.next_tile.load(Ordering::Relaxed);
                        if cur >= total_tiles {
                            break;
                        }
                        // Guided chunk size: Big cores grab 3 tiles while plenty remain, 1 tile in tail
                        let rem = total_tiles.saturating_sub(cur);
                        let grab = if is_big && rem > 24 { 3 } else { 1 };
                        let start = sh.next_tile.fetch_add(grab, Ordering::Relaxed);
                        if start >= total_tiles {
                            break;
                        }
                        let actual = (total_tiles - start).min(grab);
                        let _ = core::hint::black_box(bench_neon_fma(actual * iters_per_tile));
                        tiles_done += actual;
                    }
                    let t1 = read_ticks();

                    sh.core_elapsed_ns[slot]
                        .store(ticks_to_ns(t1.saturating_sub(t0)), Ordering::Relaxed);
                    sh.core_tiles_done[slot].store(tiles_done, Ordering::Relaxed);

                    let prev = sh.done_count.fetch_add(1, Ordering::AcqRel);
                    if prev + 1 == sh.num_workers {
                        let _g = sh.done_mu.lock().unwrap();
                        sh.done_cv.notify_one();
                    }
                }
            }));
        }

        // Wait until all persistent workers have pinned and registered their kernel TIDs
        let tids = {
            let mut g = tids_mu.lock().unwrap();
            while g.len() < n {
                g = ready_cv.wait(g).unwrap();
            }
            g.clone()
        };

        let adpf = AdpfSession::start(&tids, 4_000_000);

        Self {
            shared,
            dispatch_lock: Mutex::new(()),
            core_ids,
            fastest_core_id: topo.fastest_core_id,
            _adpf: adpf,
            _workers: workers,
        }
    }

    pub fn run_work_stealing_stress(&self) -> SchedBenchReport {
        let _serial = self.dispatch_lock.lock().unwrap();
        let total_tiles: u64 = 256;
        let iters_per_tile: u64 = 16_000;
        let total_iters: u64 = total_tiles * iters_per_tile; // 4,096,000 NEON FMA iterations
        let fastest = self.fastest_core_id;

        // 1. Baseline: Single fastest Big core warmed up (same DVFS band)
        let single_big_ns = std::thread::spawn(move || {
            let _ = pin_current_thread(fastest);
            let _ = core::hint::black_box(bench_neon_fma(120_000));
            let t0 = read_ticks();
            let _ = core::hint::black_box(bench_neon_fma(total_iters));
            let t1 = read_ticks();
            ticks_to_ns(t1.saturating_sub(t0)).max(1)
        })
        .join()
        .unwrap_or(1);

        // 2. Warmup pulse on persistent pool (ramps all clusters out of idle sleep)
        self.dispatch_tiles(32, 8_000);

        // 3. Timed zero-spawn work-stealing dispatch across all physical cores
        let wall_t0 = read_ticks();
        self.dispatch_tiles(total_tiles, iters_per_tile);
        let wall_t1 = read_ticks();
        let all_core_wall_ns = ticks_to_ns(wall_t1.saturating_sub(wall_t0)).max(1);

        if let Some(ref adpf) = self._adpf {
            adpf.report_work_ns(all_core_wall_ns as i64);
        }

        let mut per_core = Vec::with_capacity(self.core_ids.len());
        for (slot, &core_id) in self.core_ids.iter().enumerate() {
            per_core.push(CoreRunResult {
                core_id,
                tiles_done: self.shared.core_tiles_done[slot].load(Ordering::Relaxed),
                elapsed_ns: self.shared.core_elapsed_ns[slot].load(Ordering::Relaxed),
            });
        }

        let min_core_ns = per_core.iter().map(|r| r.elapsed_ns).min().unwrap_or(0);
        let max_core_ns = per_core.iter().map(|r| r.elapsed_ns).max().unwrap_or(0);
        let skew_ns = max_core_ns.saturating_sub(min_core_ns);
        let speedup = single_big_ns as f64 / all_core_wall_ns as f64;

        SchedBenchReport {
            total_iters,
            single_big_ns,
            all_core_wall_ns,
            speedup,
            min_core_ns,
            max_core_ns,
            skew_ns,
            adpf_workers: self._adpf.is_some(),
            per_core,
        }
    }

    fn dispatch_tiles(&self, total_tiles: u64, iters_per_tile: u64) {
        self.shared.next_tile.store(0, Ordering::Relaxed);
        self.shared.done_count.store(0, Ordering::Release);
        {
            let mut g = self.shared.job_mu.lock().unwrap();
            g.total_tiles = total_tiles;
            g.iters_per_tile = iters_per_tile;
            g.epoch = g.epoch.wrapping_add(1);
            self.shared.job_cv.notify_all();
        }
        let mut dg = self.shared.done_mu.lock().unwrap();
        while self.shared.done_count.load(Ordering::Acquire) < self.shared.num_workers {
            dg = self.shared.done_cv.wait(dg).unwrap();
        }
    }
}
