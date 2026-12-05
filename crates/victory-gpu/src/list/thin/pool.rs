//! Core-scaled, worker-sticky work-stealing scheduler for thin list translation
//! (`VICTORY_THIN_POOL=1`).
//!
//! Default (`VICTORY_THIN_POOL` unset): `list/thin.rs` uses a single global FIFO
//! `READY` queue, fixed `CHUNK = 1024` words, and fixed `VICTORY_THIN_THREADS`
//! (8 default / 12 in launcher). On 8c/16t CPUs, 12 workers oversubscribe the
//! machine alongside title threads + `victory-submit` + `relay`/`wide`, while
//! multi-chunk heavy lists bounce between workers between chunks (invalidating
//! thread-local `LIST_VIEWS` caches and sitting behind short lists in FIFO).
//!
//! With `VICTORY_THIN_POOL=1`:
//! - Worker count scales with [`crate::cores::frame_logical_processors`] as
//!   `(lps / 2).clamp(4, 16)` (never more than half the hardware/placed threads:
//!   6 on 6c/12t, 8 on 8c/16t or dual-CCD X3D V-Cache CCD, 12 on 12c/24t,
//!   16 on 16c/32t uniform), overridable via `VICTORY_THIN_POOL_THREADS`.
//! - Finer chunk handoff (`CHUNK = 256` words, overridable via
//!   `VICTORY_THIN_CHUNK`) starts translating medium and heavy lists 4x earlier.
//! - Each worker owns a cache-line-padded local deque. Continuation chunks of a
//!   multi-chunk `Recording` are routed to the FRONT of its `last_worker`'s
//!   local deque (keeping thread-local `LIST_VIEWS` warm and prioritizing the
//!   longest lists ahead of tiny fresh lists). Idle workers steal from the
//!   busiest victim's deque (lock-free atomic length check before locking) so a
//!   continuation never stalls behind another slow list.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Default chunk size when `VICTORY_THIN_POOL` is unset (v2.1 exact).
pub(super) const LEGACY_CHUNK: usize = 1024;

/// Finer default chunk size when `VICTORY_THIN_POOL=1`.
const POOL_CHUNK: usize = 256;

/// Off-by-default switch enabling the core-scaled work-stealing thin-list pool.
pub(crate) fn thin_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_POOL").is_some_and(|v| v == "1"))
}

/// Chunk handoff threshold in `u64` words.
#[inline]
pub(super) fn chunk_words() -> usize {
    static WORDS: OnceLock<usize> = OnceLock::new();
    *WORDS.get_or_init(|| {
        if !thin_pool_on() {
            return LEGACY_CHUNK;
        }
        std::env::var("VICTORY_THIN_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(64, 4096))
            .unwrap_or(POOL_CHUNK)
    })
}

/// Recommended list-worker count for `effective_lps` logical processors
/// available to frame-side pools: half the logical processors, clamped to
/// `[4, 16]` (6 on 6c/12t, 8 on 8c/16t or 16-LP X3D CCD, 12 on 12c/24t,
/// 16 on 16c/32t uniform).
#[inline]
pub(super) fn recommended_workers(effective_lps: usize) -> usize {
    (effective_lps / 2).clamp(4, 16)
}

/// Effective worker count when `VICTORY_THIN_POOL=1`.
pub(super) fn worker_count() -> (usize, usize) {
    let lps = crate::cores::frame_logical_processors();
    let threads = std::env::var("VICTORY_THIN_POOL_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 32))
        .unwrap_or_else(|| recommended_workers(lps));
    (threads, lps)
}

/// Sentinel indicating a `Recording` has not yet been translated by any worker.
pub(super) const NO_WORKER: usize = usize::MAX;

#[repr(align(64))]
struct WorkerDeque<T> {
    len: AtomicUsize,
    queue: Mutex<VecDeque<T>>,
}

impl<T> WorkerDeque<T> {
    fn new() -> Self {
        Self {
            len: AtomicUsize::new(0),
            queue: Mutex::new(VecDeque::with_capacity(32)),
        }
    }

    #[inline]
    fn push_front(&self, item: T) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_front(item);
        self.len.store(q.len(), Ordering::Release);
    }

    #[inline]
    fn pop_front(&self) -> Option<T> {
        if self.len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let item = q.pop_front();
        self.len.store(q.len(), Ordering::Release);
        item
    }

    #[inline]
    fn steal_back(&self) -> Option<T> {
        if self.len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let item = q.pop_back();
        self.len.store(q.len(), Ordering::Release);
        item
    }
}

/// Per-worker affinity deques + global fresh queue + condvar parker.
pub(super) struct ThinPool<T> {
    workers: Box<[WorkerDeque<T>]>,
    fresh_len: AtomicUsize,
    fresh: Mutex<VecDeque<T>>,
    pending: AtomicUsize,
    waiters: AtomicUsize,
    park_lock: Mutex<bool>, // `true` => shutdown (used in tests)
    park_cv: Condvar,
}

impl<T> ThinPool<T> {
    pub(super) fn new(num_workers: usize) -> Self {
        let workers = (0..num_workers.max(1)).map(|_| WorkerDeque::new()).collect();
        Self {
            workers,
            fresh_len: AtomicUsize::new(0),
            fresh: Mutex::new(VecDeque::with_capacity(64)),
            pending: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            park_lock: Mutex::new(false),
            park_cv: Condvar::new(),
        }
    }

    #[inline]
    fn wake_one(&self) {
        // Strict SeqCst Dekker pair with `pop_or_wait`: `push` increments
        // `pending` with `SeqCst` BEFORE checking `waiters` with `SeqCst`,
        // while `pop_or_wait` increments `waiters` with `SeqCst` (while holding
        // `park_lock`) BEFORE re-checking `pending` with `SeqCst`.
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _g = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cv.notify_one();
        }
    }

    /// Enqueues `item`. If `preferred_worker` is a valid worker index (a
    /// continuation chunk of an already-started list), pushes to the front of
    /// that worker's local deque for `LIST_VIEWS` / cache affinity and
    /// heavy-list priority; otherwise pushes to the global fresh queue.
    pub(super) fn push(&self, item: T, preferred_worker: usize) {
        if let Some(slot) = self.workers.get(preferred_worker) {
            slot.push_front(item);
        } else {
            let mut q = self.fresh.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(item);
            self.fresh_len.store(q.len(), Ordering::Release);
        }
        self.pending.fetch_add(1, Ordering::SeqCst);
        self.wake_one();
    }

    /// Attempts to acquire work without blocking:
    /// 1. Own local deque (`pop_front` — warm continuations first).
    /// 2. Global fresh queue (`pop_front` — newly started lists).
    /// 3. Work steal from the busiest other worker (`steal_back`, peeking
    ///    atomic lengths lock-free first).
    #[inline]
    pub(super) fn try_pop(&self, worker: usize) -> Option<(T, bool)> {
        if let Some(item) = self.workers[worker].pop_front() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            return Some((item, false));
        }
        if self.fresh_len.load(Ordering::Acquire) > 0 {
            let mut q = self.fresh.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(item) = q.pop_front() {
                self.fresh_len.store(q.len(), Ordering::Release);
                drop(q);
                self.pending.fetch_sub(1, Ordering::SeqCst);
                return Some((item, false));
            }
        }
        let n = self.workers.len();
        if n > 1 {
            // Find the busiest victim lock-free first so steals spread load.
            let mut best = usize::MAX;
            let mut best_len = 0usize;
            for step in 1..n {
                let idx = (worker + step) % n;
                let len = self.workers[idx].len.load(Ordering::Acquire);
                if len > best_len {
                    best_len = len;
                    best = idx;
                }
            }
            if best != usize::MAX {
                if let Some(item) = self.workers[best].steal_back() {
                    self.pending.fetch_sub(1, Ordering::SeqCst);
                    return Some((item, true));
                }
            }
            // Fallback scan in case another victim got work concurrently.
            for step in 1..n {
                let idx = (worker + step) % n;
                if let Some(item) = self.workers[idx].steal_back() {
                    self.pending.fetch_sub(1, Ordering::SeqCst);
                    return Some((item, true));
                }
            }
        }
        None
    }

    /// Pops or steals work for `worker`, parking on the condvar until work
    /// arrives or [`Self::shutdown`] is called (returns `None` on shutdown).
    pub(super) fn pop_or_wait(&self, worker: usize) -> Option<T> {
        loop {
            if let Some((item, _)) = self.try_pop(worker) {
                return Some(item);
            }
            // Brief sub-microsecond active-burst peek before locking `park_lock`.
            for _ in 0..16 {
                if self.pending.load(Ordering::Acquire) > 0 {
                    if let Some((item, _)) = self.try_pop(worker) {
                        return Some(item);
                    }
                    break;
                }
                std::hint::spin_loop();
            }
            let mut shutdown = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            if *shutdown && self.pending.load(Ordering::SeqCst) == 0 {
                return None;
            }
            // Strict Dekker ordering under `park_lock`: publish `waiters` with
            // `SeqCst` BEFORE checking `pending` with `SeqCst` so no concurrent
            // `push` can miss our wakeup.
            self.waiters.fetch_add(1, Ordering::SeqCst);
            if self.pending.load(Ordering::SeqCst) > 0 {
                self.waiters.fetch_sub(1, Ordering::SeqCst);
                drop(shutdown);
                std::thread::yield_now();
                continue;
            }
            if *shutdown {
                self.waiters.fetch_sub(1, Ordering::SeqCst);
                return None;
            }
            shutdown = self.park_cv.wait(shutdown).unwrap_or_else(|e| e.into_inner());
            self.waiters.fetch_sub(1, Ordering::SeqCst);
            if *shutdown && self.pending.load(Ordering::SeqCst) == 0 {
                return None;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn shutdown(&self) {
        let mut shutdown = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        *shutdown = true;
        self.park_cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64};
    use std::sync::{Arc, Barrier};

    #[test]
    fn recommended_workers_scales_across_cpu_topologies() {
        // 4c/8t -> 4
        assert_eq!(recommended_workers(8), 4);
        // 6c/12t -> 6 (exact half of hardware threads)
        assert_eq!(recommended_workers(12), 6);
        // 8c/16t (Ryzen 9800X3D) or dual-CCD 16c/32t X3D placed on 16 V-Cache LPs -> 8
        assert_eq!(recommended_workers(16), 8);
        // Dual-CCD X3D with 1 dedicated physical core carved for victory-submit (14 LPs) -> 7
        assert_eq!(recommended_workers(14), 7);
        // 12c/24t -> 12
        assert_eq!(recommended_workers(24), 12);
        // 16c/32t uniform / hybrid -> 16 (capped at 16)
        assert_eq!(recommended_workers(32), 16);
        // 32c/64t -> capped at 16
        assert_eq!(recommended_workers(64), 16);
    }

    struct SimRecording {
        id: usize,
        inner: Mutex<SimInner>,
        last_worker: AtomicUsize,
        done: AtomicBool,
    }

    struct SimInner {
        chunks: VecDeque<Vec<u64>>,
        scheduled: bool,
        state_hash: u64,
        out: Vec<u64>,
    }

    impl SimRecording {
        fn new(id: usize) -> Arc<Self> {
            Arc::new(Self {
                id,
                inner: Mutex::new(SimInner {
                    chunks: VecDeque::new(),
                    scheduled: false,
                    state_hash: (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    out: Vec::new(),
                }),
                last_worker: AtomicUsize::new(NO_WORKER),
                done: AtomicBool::new(false),
            })
        }

        fn push_chunk(self: &Arc<Self>, chunk: Vec<u64>, pool: &ThinPool<Arc<Self>>) {
            let schedule = {
                let mut inner = self.inner.lock().unwrap();
                inner.chunks.push_back(chunk);
                !std::mem::replace(&mut inner.scheduled, true)
            };
            if schedule {
                let pref = self.last_worker.load(Ordering::Acquire);
                pool.push(Arc::clone(self), pref);
            }
        }

        fn run(&self, worker: usize, affinity_hits: &AtomicU64, migrations: &AtomicU64) {
            let prev = self.last_worker.swap(worker, Ordering::AcqRel);
            if prev != NO_WORKER {
                if prev == worker {
                    affinity_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    migrations.fetch_add(1, Ordering::Relaxed);
                }
            }
            loop {
                let chunk = {
                    let mut inner = self.inner.lock().unwrap();
                    let Some(c) = inner.chunks.pop_front() else {
                        inner.scheduled = false;
                        return;
                    };
                    c
                };
                // Simulate ordered per-list state transition.
                let mut inner = self.inner.lock().unwrap();
                for w in chunk {
                    if w == u64::MAX {
                        self.done.store(true, Ordering::Release);
                    } else {
                        let next_hash = inner
                            .state_hash
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(w ^ (self.id as u64));
                        inner.state_hash = next_hash;
                        inner.out.push(next_hash);
                    }
                }
            }
        }
    }

    #[test]
    fn thin_pool_matches_serial_order_and_preserves_affinity() {
        // Build 120 lists: 4 heavy multi-chunk lists (32 chunks), 16 medium (6 chunks),
        // 100 small (1 chunk). Compare serial execution vs 1, 2, 4, 8 workers.
        let mut scripts: Vec<Vec<Vec<u64>>> = Vec::new();
        for id in 0..120usize {
            let n_chunks = if id < 4 {
                32
            } else if id < 20 {
                6
            } else {
                1
            };
            let mut list_chunks = Vec::with_capacity(n_chunks);
            for c in 0..n_chunks {
                let mut words: Vec<u64> = (0..16)
                    .map(|k| ((id as u64) << 20) | ((c as u64) << 8) | k)
                    .collect();
                if c + 1 == n_chunks {
                    words.push(u64::MAX);
                }
                list_chunks.push(words);
            }
            scripts.push(list_chunks);
        }

        // Serial reference output.
        let expected: Vec<Vec<u64>> = scripts
            .iter()
            .enumerate()
            .map(|(id, chunks)| {
                let mut h = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut out = Vec::new();
                for chunk in chunks {
                    for &w in chunk {
                        if w != u64::MAX {
                            h = h.wrapping_mul(6364136223846793005).wrapping_add(w ^ (id as u64));
                            out.push(h);
                        }
                    }
                }
                out
            })
            .collect();

        for num_workers in [1usize, 2, 4, 8] {
            let pool = Arc::new(ThinPool::<Arc<SimRecording>>::new(num_workers));
            let recs: Vec<Arc<SimRecording>> = (0..scripts.len()).map(SimRecording::new).collect();
            let affinity_hits = Arc::new(AtomicU64::new(0));
            let migrations = Arc::new(AtomicU64::new(0));

            std::thread::scope(|scope| {
                for w in 0..num_workers {
                    let pool = Arc::clone(&pool);
                    let hits = Arc::clone(&affinity_hits);
                    let migs = Arc::clone(&migrations);
                    scope.spawn(move || {
                        while let Some(rec) = pool.pop_or_wait(w) {
                            rec.run(w, &hits, &migs);
                        }
                    });
                }
                // Interleave chunks from multiple title recording threads.
                let max_chunks = scripts.iter().map(Vec::len).max().unwrap();
                for step in 0..max_chunks {
                    for (id, chunks) in scripts.iter().enumerate() {
                        if let Some(chunk) = chunks.get(step) {
                            recs[id].push_chunk(chunk.clone(), &pool);
                        }
                    }
                    if step & 3 == 0 {
                        std::thread::yield_now();
                    }
                }
                while !recs.iter().all(|r| r.done.load(Ordering::Acquire)) {
                    std::thread::yield_now();
                }
                pool.shutdown();
            });

            for (id, rec) in recs.iter().enumerate() {
                let actual = &rec.inner.lock().unwrap().out;
                assert_eq!(actual, &expected[id], "workers={num_workers} list={id} mismatch");
            }
        }
    }

    #[test]
    fn unset_matches_v21_defaults() {
        if std::env::var_os("VICTORY_THIN_POOL").is_none() {
            assert!(!thin_pool_on());
            assert_eq!(chunk_words(), LEGACY_CHUNK);
        }
    }

    #[test]
    fn work_stealing_unblocks_continuation_when_preferred_worker_is_busy() {
        let pool = Arc::new(ThinPool::<u32>::new(2));
        let w0_started = Arc::new(AtomicBool::new(false));
        let release_w0 = Arc::new(AtomicBool::new(false));
        let stolen_by = Arc::new(AtomicUsize::new(usize::MAX));

        std::thread::scope(|scope| {
            // Worker 0 blocks on job 100 until released.
            {
                let pool = Arc::clone(&pool);
                let started = Arc::clone(&w0_started);
                let release = Arc::clone(&release_w0);
                scope.spawn(move || {
                    while let Some(job) = pool.pop_or_wait(0) {
                        if job == 100 {
                            started.store(true, Ordering::Release);
                            while !release.load(Ordering::Acquire) {
                                std::thread::yield_now();
                            }
                        }
                    }
                });
            }

            // Wait until Worker 0 is holding job 100 before starting Worker 1
            // so Worker 1 cannot steal job 100 ahead of Worker 0.
            pool.push(100, 0);
            let start_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !w0_started.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < start_deadline, "worker 0 failed to pick up job 100");
                std::thread::yield_now();
            }

            // Worker 1 must steal job 200 even though job 200 preferred worker 0.
            {
                let pool = Arc::clone(&pool);
                let stolen_by = Arc::clone(&stolen_by);
                scope.spawn(move || {
                    while let Some(job) = pool.pop_or_wait(1) {
                        if job == 200 {
                            stolen_by.store(1, Ordering::Release);
                        }
                    }
                });
            }

            // Route continuation 200 to busy worker 0: idle worker 1 must steal it.
            pool.push(200, 0);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while stolen_by.load(Ordering::Acquire) == usize::MAX {
                assert!(std::time::Instant::now() < deadline, "worker 1 failed to steal blocked continuation");
                std::thread::yield_now();
            }
            release_w0.store(true, Ordering::Release);
            pool.shutdown();
        });
        assert_eq!(stolen_by.load(Ordering::Acquire), 1);
    }

    #[test]
    fn pop_or_wait_never_loses_wakeup_under_contention() {
        // Hammer the Dekker park/wake boundary across 1, 2, and 4 workers with
        // single-item synchronous handoffs: any lost wakeup stalls past the
        // deadline and fails the test deterministically.
        for num_workers in [1usize, 2, 4] {
            let pool = Arc::new(ThinPool::<u64>::new(num_workers));
            let done = Arc::new(AtomicU64::new(0));
            const ITERS: u64 = 4_000;
            std::thread::scope(|scope| {
                for w in 0..num_workers {
                    let pool = Arc::clone(&pool);
                    let done = Arc::clone(&done);
                    scope.spawn(move || {
                        while let Some(v) = pool.pop_or_wait(w) {
                            done.store(v, Ordering::Release);
                        }
                    });
                }
                for step in 1..=ITERS {
                    let pref = if step & 1 == 0 { NO_WORKER } else { (step as usize) % num_workers };
                    pool.push(step, pref);
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                    while done.load(Ordering::Acquire) != step {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "lost wakeup in ThinPool (workers={num_workers}, step={step})"
                        );
                        std::thread::yield_now();
                    }
                }
                pool.shutdown();
            });
            assert_eq!(done.load(Ordering::Acquire), ITERS);
        }
    }

    /// Multi-worker scaling benchmark (1, 2, 4, 8 workers) simulating the HEAVY
    /// frame list distribution (204 lists/f: 1 heavy list + 15 medium +
    /// 188 small, with realistic LIST_VIEWS cold-reset penalty on worker
    /// migration) comparing `ThinPool` vs the legacy global FIFO queue.
    #[test]
    fn thin_pool_scaling_timing() {
        // Synthetic per-draw translation work (deterministic hash loop) so
        // 1-worker frame ~12 ms in release and scales cleanly across 1, 2, 4, 8 workers.
        #[inline(never)]
        fn simulate_chunk(seed: u64, ops: usize, cold_list_views: bool) -> u64 {
            // Cold LIST_VIEWS after worker migration forces re-creating cached
            // views (~35% extra work on that chunk).
            let iters = ops + if cold_list_views { ops / 3 } else { 0 };
            let mut x = seed | 1;
            for _ in 0..iters {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                x ^= x >> 29;
            }
            std::hint::black_box(x)
        }

        const DIV: usize = if cfg!(debug_assertions) { 20 } else { 1 };
        struct Job {
            chunks: usize,
            ops_per_chunk: usize,
        }
        let mut jobs = Vec::with_capacity(204);
        jobs.push(Job { chunks: 24, ops_per_chunk: (12_000 / DIV).max(32) }); // longest list
        for _ in 0..15 {
            jobs.push(Job { chunks: 6, ops_per_chunk: (9_000 / DIV).max(32) });
        }
        for _ in 0..188 {
            jobs.push(Job { chunks: 1, ops_per_chunk: (6_500 / DIV).max(32) });
        }

        struct FrameRec {
            chunks: Mutex<(VecDeque<usize>, bool)>,
            last_worker: AtomicUsize,
            done_chunks: AtomicUsize,
            target_chunks: usize,
        }

        const FRAMES: usize = 8;

        let run_bench = |num_workers: usize, use_pool: bool| -> (f64, u64, u64) {
            let pool = Arc::new(ThinPool::<Arc<FrameRec>>::new(num_workers));
            let fifo = Arc::new((Mutex::new((VecDeque::<Arc<FrameRec>>::new(), false)), Condvar::new()));
            let migrations = Arc::new(AtomicU64::new(0));
            let steals = Arc::new(AtomicU64::new(0));
            let barrier = Arc::new(Barrier::new(num_workers + 1));

            let mut total_ms = 0.0;
            std::thread::scope(|scope| {
                for w in 0..num_workers {
                    let pool = Arc::clone(&pool);
                    let fifo = Arc::clone(&fifo);
                    let migrations = Arc::clone(&migrations);
                    let steals = Arc::clone(&steals);
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        let mut cached_rec_ptr = 0usize;
                        barrier.wait();
                        loop {
                            let rec = if use_pool {
                                if let Some((r, stolen)) = pool.try_pop(w) {
                                    if stolen {
                                        steals.fetch_add(1, Ordering::Relaxed);
                                    }
                                    r
                                } else {
                                    let Some(r) = pool.pop_or_wait(w) else { break };
                                    r
                                }
                            } else {
                                let mut g = fifo.0.lock().unwrap();
                                loop {
                                    if let Some(r) = g.0.pop_front() {
                                        break r;
                                    }
                                    if g.1 {
                                        return;
                                    }
                                    g = fifo.1.wait(g).unwrap();
                                }
                            };
                            let ptr = Arc::as_ptr(&rec) as usize;
                            let prev = rec.last_worker.swap(w, Ordering::AcqRel);
                            let cold = prev != NO_WORKER && cached_rec_ptr != ptr;
                            if prev != NO_WORKER && prev != w {
                                migrations.fetch_add(1, Ordering::Relaxed);
                            }
                            cached_rec_ptr = ptr;
                            loop {
                                let ops = {
                                    let mut g = rec.chunks.lock().unwrap();
                                    let Some(ops) = g.0.pop_front() else {
                                        g.1 = false;
                                        break;
                                    };
                                    ops
                                };
                                simulate_chunk(ptr as u64 ^ ops as u64, ops, cold);
                                rec.done_chunks.fetch_add(1, Ordering::Release);
                            }
                        }
                    });
                }

                barrier.wait();
                for _ in 0..FRAMES {
                    let recs: Vec<Arc<FrameRec>> = jobs
                        .iter()
                        .map(|j| {
                            Arc::new(FrameRec {
                                chunks: Mutex::new((VecDeque::new(), false)),
                                last_worker: AtomicUsize::new(NO_WORKER),
                                done_chunks: AtomicUsize::new(0),
                                target_chunks: j.chunks,
                            })
                        })
                        .collect();
                    let t0 = std::time::Instant::now();
                    // Feed chunks in wave order mimicking concurrent title recording.
                    let max_c = 24usize;
                    for step in 0..max_c {
                        for (i, j) in jobs.iter().enumerate() {
                            if step < j.chunks {
                                let rec = &recs[i];
                                let schedule = {
                                    let mut g = rec.chunks.lock().unwrap();
                                    g.0.push_back(j.ops_per_chunk);
                                    !std::mem::replace(&mut g.1, true)
                                };
                                if schedule {
                                    if use_pool {
                                        let pref = rec.last_worker.load(Ordering::Acquire);
                                        pool.push(Arc::clone(rec), pref);
                                    } else {
                                        let mut g = fifo.0.lock().unwrap();
                                        g.0.push_back(Arc::clone(rec));
                                        fifo.1.notify_one();
                                    }
                                }
                            }
                        }
                    }
                    while !recs
                        .iter()
                        .all(|r| r.done_chunks.load(Ordering::Acquire) == r.target_chunks)
                    {
                        std::hint::spin_loop();
                    }
                    total_ms += t0.elapsed().as_secs_f64() * 1e3;
                }

                if use_pool {
                    pool.shutdown();
                } else {
                    let mut g = fifo.0.lock().unwrap();
                    g.1 = true;
                    fifo.1.notify_all();
                }
            });

            (
                total_ms / FRAMES as f64,
                migrations.load(Ordering::Relaxed) / FRAMES as u64,
                steals.load(Ordering::Relaxed) / FRAMES as u64,
            )
        };

        println!("=== thin_pool scaling timing ({FRAMES} frames, 204 lists/f, heavy+medium+small) ===");
        let (pool_1w, _, _) = run_bench(1, true);
        let (fifo_1w, _, _) = run_bench(1, false);
        println!(
            "1w: ThinPool={pool_1w:.3} ms/f (1.00x) | LegacyFIFO={fifo_1w:.3} ms/f (1.00x)"
        );
        let mut pool_8w = pool_1w;
        for w in [2usize, 4, 8] {
            let (p_ms, p_mig, p_steal) = run_bench(w, true);
            let (f_ms, f_mig, _) = run_bench(w, false);
            if w == 8 {
                pool_8w = p_ms;
            }
            println!(
                "{w}w: ThinPool={p_ms:.3} ms/f ({:.2}x vs 1w, mig={p_mig}/f, steals={p_steal}/f) | LegacyFIFO={f_ms:.3} ms/f ({:.2}x vs 1w, mig={f_mig}/f)",
                pool_1w / p_ms.max(1e-6),
                fifo_1w / f_ms.max(1e-6),
            );
        }
        assert!(
            pool_8w < pool_1w * 0.65,
            "8 workers must scale cleanly over 1 worker: 1w={pool_1w:.3}ms, 8w={pool_8w:.3}ms"
        );
    }
}
