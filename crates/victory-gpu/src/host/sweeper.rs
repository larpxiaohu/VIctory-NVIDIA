//! The once-a-second sweep ([`super::sweep`]) on a thread of its own, at a
//! priority below normal, in place of the submitting thread
//! (`VICTORY_SWEEP_OFF_THREAD=1`; off by default).
//!
//! Hand-ported from Darner `02c8969` (Darner contributors).
//!
//! Why: `Host::submit` swept inline once a second at a moment nothing was in
//! the air, stalling the submitting thread (and settling flights when
//! `VICTORY_PRESENT_SENT` is active). Moving the once-a-second pass to a
//! dedicated below-normal background thread woken via an atomic flag removes
//! those pauses from the submitting thread.
//!
//! What moves: the entire once-a-second `sweep_pass` (residency refresh,
//! pressure trims, pool room reclaim, library trim, window/staging/texture
//! `let_go_idle`, and slot eviction in parts of the textures table) plus, in
//! diagnostics builds, the periodic memory census of `crate::copystat::log`.
//!
//! What stays on the submitting thread:
//! - The once-a-second atomic gate and atomic wakeup word ([`ask`]): never
//!   waits.
//! - `crate::inplace::tick` (per-submission diagnostic probe).
//! - `crate::resource::slot_evict_ready` (when `VICTORY_SLOT_EVICT_ASIDE=1`
//!   runs without `VICTORY_SWEEP_OFF_THREAD=1`).
//! - With `VICTORY_UPCOPY_CHECK=1`, the sweep stays inline so `upcheck::at_rest`
//!   sees the card at rest.
//!
//! Safety & lock discipline:
//! - Every reclaimed object is checked under its own table/slot lock for
//!   zero external references (`Arc::strong_count == 1`, `references == 1`,
//!   and idle time + frame age) and retired via [`super::retire`], which holds
//!   objects until every started and queued submission (plus `bury_lag`) has
//!   finished on the card.
//! - Slot eviction on this thread walks `textures()` in `SLOT_LOOK_PART`
//!   chunks, drops `textures()` before querying `SHADER_HEAPS` or resetting
//!   slots, try-locks `HostHeap::made`, and drops `ViewRefs` outside all locks.
//! - Passes run one at a time on a single thread; a sweep requested while a
//!   pass runs replaces any unstarted request ("newest wins", [`Line`]).
//! - Between steps (never with any lock held), [`slice`] yields for [`YIELD`]
//!   whenever work since the last yield exceeds [`SLICE`].

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the whole sweep runs on its own background thread
/// (`VICTORY_SWEEP_OFF_THREAD=1`; off when unset).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_SWEEP_OFF_THREAD")
}

/// What a pass is to do, taken at once ([`Line::take`]).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Due {
    /// A whole sweep, asked for at this moment (`now_ms`).
    pub(crate) whole: Option<u64>,
    /// The memory census (diagnostics).
    pub(crate) census: bool,
}

/// Lock-free wakeup slot for the sweeper thread: asking never waits (atomics
/// only), and a new request before the previous one starts replaces it.
pub(crate) struct Line {
    whole: AtomicU64,
    census: AtomicBool,
    worker: OnceLock<std::thread::Thread>,
    /// Requests that replaced an unstarted request.
    replaced: AtomicU64,
}

impl Line {
    pub(crate) const fn new() -> Self {
        Self {
            whole: AtomicU64::new(0),
            census: AtomicBool::new(false),
            worker: OnceLock::new(),
            replaced: AtomicU64::new(0),
        }
    }

    /// Registers the current thread as the worker to unpark on requests.
    pub(crate) fn serve_here(&self) {
        let _ = self.worker.set(std::thread::current());
    }

    /// Requests a whole sweep at `now` (ms). Returns true if it replaced an
    /// unstarted request.
    pub(crate) fn ask_whole(&self, now: u64) -> bool {
        let replaced = self.whole.swap(now.max(1), Ordering::AcqRel) != 0;
        if replaced {
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.wake();
        replaced
    }

    /// Requests a diagnostics memory census on the sweeper thread.
    pub(crate) fn ask_census(&self) {
        self.census.store(true, Ordering::Release);
        self.wake();
    }

    fn wake(&self) {
        if let Some(worker) = self.worker.get() {
            worker.unpark();
        }
    }

    /// Atomically takes whatever work is pending; `None` if nothing is due.
    pub(crate) fn take(&self) -> Option<Due> {
        let whole = self.whole.swap(0, Ordering::AcqRel);
        let census = self.census.swap(false, Ordering::AcqRel);
        (whole != 0 || census).then_some(Due { whole: (whole != 0).then_some(whole), census })
    }

    /// Waits for the next due item on the worker thread. An `unpark` delivered
    /// before `park` wakes immediately so no request is lost.
    pub(crate) fn next(&self) -> Due {
        loop {
            if let Some(due) = self.take() {
                return due;
            }
            std::thread::park();
        }
    }
}

static LINE: Line = Line::new();

/// Lazily spawns the background sweep thread once; returns whether it exists.
fn thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        let made = std::thread::Builder::new().name("victory-sweep".into()).spawn(run).is_ok();
        if made {
            tracing::info!("the sweep's thread is made: the whole sweep runs there (VICTORY_SWEEP_OFF_THREAD)");
        } else {
            tracing::warn!("the sweep's thread was not made; the sweep stays on the submitting thread");
        }
        made
    })
}

fn run() {
    if !super::affinity::hint_e_cores("victory-sweep") {
        crate::cores::keep_off_the_frames_cores("victory-sweep");
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: lowers only this background thread's scheduling priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    HERE.set(true);
    LINE.serve_here();
    loop {
        let due = LINE.next();
        SLICES.with_borrow_mut(|s| *s = Slices::begin("the pass's start"));
        if let Some(now) = due.whole {
            super::sweep_pass(now, false);
        }
        if due.census {
            slice("the memory census");
            #[cfg(feature = "diagnostics")]
            crate::copystat::log_memory();
        }
        let done = SLICES.with_borrow_mut(Slices::end);
        STATS.pass(&done);
        line();
    }
}

/// Schedules a whole sweep at `now`; returns `false` if the worker thread
/// could not be started (caller sweeps inline). Never waits.
pub(crate) fn ask(now: u64) -> bool {
    if !thread() {
        return false;
    }
    LINE.ask_whole(now);
    true
}

/// Schedules the diagnostics memory census on the sweep thread when [`on`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn ask_census() -> bool {
    if !on() || !thread() {
        return false;
    }
    LINE.ask_census();
    true
}

thread_local! {
    static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SLICES: RefCell<Slices> = RefCell::new(Slices::begin(""));
}

/// Whether the current thread is the background sweep thread.
pub(crate) fn here() -> bool {
    HERE.get()
}

/// Maximum continuous work before yielding between steps.
pub(crate) const SLICE: Duration = Duration::from_millis(5);
/// Yield duration between slices.
const YIELD: Duration = Duration::from_millis(1);

/// Tracks active work time (excluding yields), longest step, and yield count.
#[derive(Debug)]
pub(crate) struct Slices {
    step: &'static str,
    step_work: Duration,
    mark: Instant,
    since_yield: Duration,
    work: Duration,
    longest_step: (Duration, &'static str),
    yields: u64,
}

impl Slices {
    pub(crate) fn begin(step: &'static str) -> Self {
        Self {
            step,
            step_work: Duration::ZERO,
            mark: Instant::now(),
            since_yield: Duration::ZERO,
            work: Duration::ZERO,
            longest_step: (Duration::ZERO, ""),
            yields: 0,
        }
    }

    fn run(&mut self) {
        let now = Instant::now();
        let ran = now - self.mark;
        self.step_work += ran;
        self.since_yield += ran;
        self.mark = now;
    }

    fn close_step(&mut self) {
        if self.step_work > self.longest_step.0 {
            self.longest_step = (self.step_work, self.step);
        }
        self.step_work = Duration::ZERO;
    }

    /// Transitions to `step` and invokes `pause` if work since the last yield
    /// has reached `most`.
    pub(crate) fn between(&mut self, step: &'static str, most: Duration, pause: impl FnOnce()) {
        self.run();
        if step != self.step {
            self.close_step();
            self.step = step;
        }
        if self.since_yield >= most {
            self.work += std::mem::take(&mut self.since_yield);
            pause();
            self.yields += 1;
            self.mark = Instant::now();
        }
    }

    pub(crate) fn end(&mut self) -> Self {
        self.run();
        self.close_step();
        self.work += std::mem::take(&mut self.since_yield);
        std::mem::replace(self, Self::begin(""))
    }
}

/// On the sweep thread, between steps (NEVER with any lock held): switches the
/// active step label and yields if continuous work exceeded [`SLICE`]. No-op
/// on all other threads.
pub(crate) fn slice(step: &'static str) {
    if here() {
        SLICES.with_borrow_mut(|s| s.between(step, SLICE, || std::thread::sleep(YIELD)));
    }
}

/// Drops `items` in small batches on the sweep thread (never hold a lock),
/// yielding via [`slice`] after each batch so large D3D12 COM teardowns do not
/// monopolize WDDM VidMm or stall hot frame/submit threads. Off the sweep
/// thread, drops `items` directly with no extra work.
pub(crate) fn drop_paced<T>(step: &'static str, items: Vec<T>, batch: usize) {
    if items.is_empty() {
        return;
    }
    if !here() {
        drop(items);
        return;
    }
    let batch = batch.max(1);
    let mut iter = items.into_iter();
    loop {
        let mut n = 0;
        for item in iter.by_ref() {
            drop(item);
            n += 1;
            if n >= batch {
                break;
            }
        }
        if n == 0 {
            break;
        }
        slice(step);
        if n < batch {
            break;
        }
    }
}

/// Locks whose hold duration is measured on the sweep thread ([`held`]).
#[derive(Clone, Copy)]
pub(crate) enum Held {
    /// `textures()` during a chunk of slot eviction's look.
    SlotLook,
    /// `SHADER_HEAPS` read lock during slot eviction's heap scan.
    Heaps,
    /// `textures()` during `resource::let_go_idle`.
    TexturesLook,
    /// `shadow::LOOSE` write lock during `shadow::let_go_idle`.
    Windows,
}

const HELD_NAMES: [&str; 4] = [
    "the textures (slot eviction, a part)",
    "the heaps (slot eviction)",
    "the textures (sweep)",
    "the windows (write)",
];

/// On the sweep thread: records the hold duration of `what` from `since`.
pub(crate) fn held(what: Held, since: Instant) {
    if here() {
        STATS.held[what as usize].fetch_max(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// On the sweep thread: counts a pool skipped because its lock was busy.
pub(crate) fn skipped() {
    if here() {
        STATS.skipped.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records the submitting thread's time spent on sweep duties (gate + wakeup).
pub(crate) fn submit_side(took: Duration) {
    STATS.asks.fetch_add(1, Ordering::Relaxed);
    STATS.submit_us.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

struct Stats {
    passes: AtomicU64,
    work_us: AtomicU64,
    longest_pass_us: AtomicU64,
    longest_step: Mutex<(Duration, &'static str)>,
    yields: AtomicU64,
    asks: AtomicU64,
    submit_us: AtomicU64,
    skipped: AtomicU64,
    held: [AtomicU64; 4],
    line_at: AtomicU64,
}

static STATS: Stats = Stats {
    passes: AtomicU64::new(0),
    work_us: AtomicU64::new(0),
    longest_pass_us: AtomicU64::new(0),
    longest_step: Mutex::new((Duration::ZERO, "")),
    yields: AtomicU64::new(0),
    asks: AtomicU64::new(0),
    submit_us: AtomicU64::new(0),
    skipped: AtomicU64::new(0),
    held: [const { AtomicU64::new(0) }; 4],
    line_at: AtomicU64::new(0),
};

impl Stats {
    fn pass(&self, done: &Slices) {
        let us = done.work.as_micros() as u64;
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.work_us.fetch_add(us, Ordering::Relaxed);
        self.longest_pass_us.fetch_max(us, Ordering::Relaxed);
        self.yields.fetch_add(done.yields, Ordering::Relaxed);
        let mut longest = self.longest_step.lock().unwrap_or_else(|e| e.into_inner());
        if done.longest_step.0 > longest.0 {
            *longest = done.longest_step;
        }
    }
}

/// Emits the `sweep aside:` summary line at most once a second.
fn line() {
    let now = super::now_ms();
    let at = STATS.line_at.load(Ordering::Relaxed);
    if now < at + 1000 {
        return;
    }
    STATS.line_at.store(now, Ordering::Relaxed);
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let ms = |us: u64| us as f64 / 1e3;
    let (step_took, step) = std::mem::take(&mut *STATS.longest_step.lock().unwrap_or_else(|e| e.into_inner()));
    let held: Vec<String> = STATS
        .held
        .iter()
        .zip(HELD_NAMES)
        .filter_map(|(us, name)| {
            let us = take(us);
            (us > 0).then(|| format!("{name} {:.1} ms", ms(us)))
        })
        .collect();
    tracing::info!(
        "sweep aside: {} passes, {:.1} ms of work (longest pass {:.1} ms, longest step {:.1} ms: {step}), {} yields, {} replaced \
         before they began; the submitting thread {:.2} ms on sweep duties in {} words; {} skipped for locks; longest lock holds: {}",
        take(&STATS.passes),
        ms(take(&STATS.work_us)),
        ms(take(&STATS.longest_pass_us)),
        step_took.as_secs_f64() * 1e3,
        take(&STATS.yields),
        take(&LINE.replaced),
        ms(take(&STATS.submit_us)),
        take(&STATS.asks),
        take(&STATS.skipped),
        if held.is_empty() { "none".to_owned() } else { held.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::{Due, Line, Slices};
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;

    fn leaked() -> &'static Line {
        Box::leak(Box::new(Line::new()))
    }

    #[test]
    fn a_sweep_asked_for_is_taken_by_the_serving_thread() {
        let line = leaked();
        let me = std::thread::current().id();
        let (ready, is_ready) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            line.serve_here();
            ready.send(()).unwrap();
            let due = line.next();
            (std::thread::current().id(), due)
        });
        is_ready.recv().unwrap();
        assert!(!line.ask_whole(1234));
        let (them, due) = worker.join().unwrap();
        assert_ne!(them, me);
        assert_eq!(due, Due { whole: Some(1234), census: false });
    }

    #[test]
    fn sweeps_asked_while_a_pass_runs_never_wait_and_the_newest_wins() {
        let line = leaked();
        let gate = Arc::new(Barrier::new(2));
        let (began, has_begun) = mpsc::channel();
        let worker = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                line.serve_here();
                let mut seen = Vec::new();
                for _ in 0..2 {
                    let due = line.next();
                    seen.push(due.whole.unwrap());
                    began.send(()).unwrap();
                    gate.wait();
                }
                seen
            })
        };
        line.ask_whole(1);
        has_begun.recv().unwrap();
        let (said, all_said) = mpsc::channel();
        std::thread::spawn(move || {
            assert!(!line.ask_whole(2));
            assert!(line.ask_whole(3));
            assert!(line.ask_whole(4));
            said.send(()).unwrap();
        });
        all_said.recv_timeout(Duration::from_secs(5)).expect("asking waited for the pass");
        gate.wait();
        has_begun.recv().unwrap();
        gate.wait();
        assert_eq!(worker.join().unwrap(), vec![1, 4]);
        assert_eq!(line.replaced.load(Relaxed), 2);
        assert!(line.take().is_none());
    }

    #[test]
    fn the_census_goes_with_the_next_pass_once() {
        let line = leaked();
        line.ask_census();
        line.ask_census();
        line.ask_whole(5);
        assert_eq!(line.take(), Some(Due { whole: Some(5), census: true }));
        assert!(line.take().is_none());
    }

    #[test]
    fn a_word_given_before_the_thread_parks_is_not_lost() {
        let line = leaked();
        assert!(line.take().is_none());
        line.ask_census();
        let worker = std::thread::spawn(move || {
            line.serve_here();
            line.next()
        });
        assert_eq!(worker.join().unwrap(), Due { whole: None, census: true });
    }

    #[test]
    fn a_long_pass_yields_between_slices_and_counts_only_its_work() {
        let work = |ms: u64| {
            let began = std::time::Instant::now();
            while began.elapsed() < Duration::from_millis(ms) {
                std::hint::spin_loop();
            }
        };
        const MOST: Duration = Duration::from_millis(20);
        let mut s = Slices::begin("first");
        let mut paused = 0;
        work(2);
        s.between("second", MOST, || paused += 1);
        assert_eq!(paused, 0, "2 ms of work is under the slice");
        work(25);
        s.between("second", MOST, || {
            paused += 1;
            std::thread::sleep(Duration::from_millis(300));
        });
        assert_eq!(paused, 1, "27 ms of work is over it");
        work(1);
        let done = s.end();
        assert_eq!(done.yields, 1);
        assert!(done.work >= Duration::from_millis(28), "{:?}", done.work);
        assert!(done.work < Duration::from_millis(300), "the yield counted as work: {:?}", done.work);
        assert_eq!(done.longest_step.1, "second");
    }
}
