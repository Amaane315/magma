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
    pub active_cores: usize,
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
    ready_count: AtomicUsize,
    go_epoch: AtomicU64,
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
            ready_count: AtomicUsize::new(0),
            go_epoch: AtomicU64::new(0),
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

                    // Phase 1 Rendezvous: announce awake & wait for simultaneous t=0 launch
                    sh.ready_count.fetch_add(1, Ordering::AcqRel);
                    while sh.go_epoch.load(Ordering::Acquire) < local_epoch {
                        core::hint::spin_loop();
                    }

                    // Phase 2 Guided Lock-Free Micro-Tile Work-Stealing
                    let t0 = read_ticks();
                    let mut tiles_done = 0u64;
                    loop {
                        let cur = sh.next_tile.load(Ordering::Relaxed);
                        if cur >= total_tiles {
                            break;
                        }
                        let rem = total_tiles.saturating_sub(cur);
                        let grab = if is_big && rem > 32 { 3 } else { 1 };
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
        let total_iters: u64 = total_tiles * iters_per_tile;
        let fastest = self.fastest_core_id;

        // 1. Baseline: single fastest Big core (warmed up)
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

        // 2. Warmup pulse wakes all 8 clusters out of idle DVFS before timed run
        let _ = self.dispatch_tiles_timed(64, 8_000);

        // 3. Timed Two-Phase Rendezvous All-Core Dispatch (0 sleeping cores!)
        let all_core_wall_ns = self.dispatch_tiles_timed(total_tiles, iters_per_tile).max(1);

        if let Some(ref adpf) = self._adpf {
            adpf.report_work_ns(all_core_wall_ns as i64);
        }

        let mut per_core = Vec::with_capacity(self.core_ids.len());
        let mut active_cores = 0usize;
        for (slot, &core_id) in self.core_ids.iter().enumerate() {
            let tiles = self.shared.core_tiles_done[slot].load(Ordering::Relaxed);
            if tiles > 0 {
                active_cores += 1;
            }
            per_core.push(CoreRunResult {
                core_id,
                tiles_done: tiles,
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
            active_cores,
            adpf_workers: self._adpf.is_some(),
            per_core,
        }
    }

    fn dispatch_tiles_timed(&self, total_tiles: u64, iters_per_tile: u64) -> u64 {
        self.shared.next_tile.store(0, Ordering::Relaxed);
        self.shared.ready_count.store(0, Ordering::Release);
        self.shared.done_count.store(0, Ordering::Release);

        let next_epoch = {
            let mut g = self.shared.job_mu.lock().unwrap();
            g.total_tiles = total_tiles;
            g.iters_per_tile = iters_per_tile;
            g.epoch = g.epoch.wrapping_add(1);
            let ep = g.epoch;
            self.shared.job_cv.notify_all();
            ep
        };

        // Wait up to 4ms for all N workers to wake from kernel futex before starting t=0 clock
        let wake_t0 = read_ticks();
        while self.shared.ready_count.load(Ordering::Acquire) < self.shared.num_workers {
            if ticks_to_ns(read_ticks().saturating_sub(wake_t0)) > 4_000_000 {
                break;
            }
            std::thread::yield_now();
        }

        // Release all cores simultaneously at exact t=0
        let wall_t0 = read_ticks();
        self.shared.go_epoch.store(next_epoch, Ordering::Release);

        let mut dg = self.shared.done_mu.lock().unwrap();
        while self.shared.done_count.load(Ordering::Acquire) < self.shared.num_workers {
            dg = self.shared.done_cv.wait(dg).unwrap();
        }
        let wall_t1 = read_ticks();
        ticks_to_ns(wall_t1.saturating_sub(wall_t0))
    }
}
