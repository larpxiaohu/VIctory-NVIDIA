//! Optional CPU work counters. Times sum across workers and can overlap.
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use std::time::Instant;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CPU_COUNTS").is_some_and(|v| v == "1"))
}

pub(crate) struct Counter(AtomicU64);
impl Counter {
    const fn new() -> Self {
        Self(AtomicU64::new(0))
    }
    pub(crate) fn add(&self, n: u64) {
        self.0.fetch_add(n, Relaxed);
    }
    pub(crate) fn elapsed(&self, start: Instant) {
        self.add(start.elapsed().as_nanos() as u64);
    }
    fn take(&self) -> u64 {
        self.0.swap(0, Relaxed)
    }
}

macro_rules! counters {
    ($($name:ident),*) => { $(pub(crate) static $name: Counter = Counter::new();)* };
}

counters!(
    LIST_CYCLES,
    FRAMES,
    CHECKS,
    DIRTY,
    CHECK_NS,
    LOCKS,
    WAIT_NS,
    HOLD_NS,
    REQUESTS,
    MISSES,
    LARGER,
    CREATED,
    CREATE_NS,
    FREED,
    FREE_NS,
    TABLES,
    MULTI,
    CALLS,
    COPY_NS,
    MULTI_CALLS,
    MULTI_NS,
    SINGLE_COPIES,
    BATCHED_DESCRIPTORS,
    UNWRITTEN_TWINS,
    ASK_CALLS,
    ASK_WORK_NS,
    ASK_KERNEL_NS,
    ASK_CYCLES,
    ASK_GWW_CALLS,
    ASK_GWW_KIB,
    ASK_GWW_DIRTY4K,
    ASK_GWW_REFUSED,
    ASK_REQ_KIB,
    ALL_GWW_CALLS,
    ALL_GWW_KIB,
    ALL_GWW_NS,
    ALL_GWW_DIRTY4K,
    ALL_GWW_REFUSED
);

// Cache probes are hot. Give each thread a separate cache line in the common case.
#[repr(align(64))]
struct Probes([Counter; 5]);
static PROBES: [Probes; 128] = [const { Probes([const { Counter::new() }; 5]) }; 128];
static NEXT_PROBE: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static PROBE: usize = NEXT_PROBE.fetch_add(1, Relaxed) as usize % PROBES.len();
}

#[repr(align(64))]
struct Retirement([Counter; 7]);
static RETIREMENT: [Retirement; 128] = [const { Retirement([const { Counter::new() }; 7]) }; 128];

pub(crate) fn kept_wait(wait: Option<std::time::Duration>) {
    let counters = &RETIREMENT[PROBE.with(|i| *i)].0;
    if let Some(wait) = wait {
        counters[4].add(1);
        counters[5].add(wait.as_nanos() as u64);
    } else {
        counters[6].add(1);
    }
}

pub(crate) fn retirement_slots(n: u64) {
    RETIREMENT[PROBE.with(|i| *i)].0[0].add(n);
}

pub(crate) fn retirement_publish(start: Instant) {
    RETIREMENT[PROBE.with(|i| *i)].0[3].elapsed(start);
}

pub(crate) fn retirement_lock(wait: std::time::Duration) {
    let elapsed = wait.as_nanos() as u64;
    let counters = &RETIREMENT[PROBE.with(|i| *i)].0;
    counters[1].add(1);
    counters[2].add(elapsed);
}

pub(crate) enum Probe { Hit, Collision, Stale, Empty, Dead }
pub(crate) fn probe(kind: Probe) {
    PROBES[PROBE.with(|i| *i)].0[kind as usize].add(1);
}

#[derive(Default)]
pub(crate) struct Worker {
    pub(crate) slot: usize,
    pub(crate) busy: u64,
    pub(crate) draws: u64,
    pub(crate) lists: u64,
}

#[derive(Default)]
pub(crate) struct Recording {
    pub(crate) span: Option<(Instant, Instant)>,
    pub(crate) workers: Vec<Worker>,
}

impl Recording {
    pub(crate) fn extend(&mut self, start: Instant, end: Instant) {
        let (a, b) = self.span.get_or_insert((start, end));
        *a = (*a).min(start);
        *b = (*b).max(end);
    }
    pub(crate) fn worker(&mut self, slot: usize) -> &mut Worker {
        let at = self.workers.iter().position(|w| w.slot == slot).unwrap_or_else(|| {
            self.workers.push(Worker { slot, ..Worker::default() });
            self.workers.len() - 1
        });
        &mut self.workers[at]
    }
}

thread_local! {
    static FRAME: std::cell::RefCell<Recording> = Default::default();
}
pub(crate) static WORKERS: Counter = Counter::new();
pub(crate) static SUBMIT_WAIT: Counter = Counter::new();
counters!(SPAN, MAX_BUSY, SUM_BUSY, MAX_LIST, SUM_LIST, MAX_DRAWS, SUM_DRAWS, LONG_LIST, MEASURED);

pub(crate) fn submitted(list: Recording) {
    let Some((start, end)) = list.span else { return };
    FRAME.with_borrow_mut(|frame| {
        frame.extend(start, end);
        let mut busy = 0;
        for part in list.workers {
            busy += part.busy;
            let worker = frame.worker(part.slot);
            worker.busy += part.busy;
            worker.draws += part.draws;
            worker.lists += part.lists;
        }
        // This slot is kept separately because one list may migrate between workers.
        BIGGEST_LIST.set(BIGGEST_LIST.get().max(busy));
    });
}
thread_local! { static BIGGEST_LIST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }

pub(crate) fn present() {
    FRAME.with_borrow_mut(|frame| {
        if let Some((first, last)) = frame.span.take() {
            SPAN.add((last - first).as_nanos() as u64);
            MAX_BUSY.add(frame.workers.iter().map(|w| w.busy).max().unwrap_or(0));
            MAX_DRAWS.add(frame.workers.iter().map(|w| w.draws).max().unwrap_or(0));
            MAX_LIST.add(frame.workers.iter().map(|w| w.lists).max().unwrap_or(0));
            LONG_LIST.add(BIGGEST_LIST.replace(0));
            for w in frame.workers.drain(..) {
                SUM_BUSY.add(w.busy);
                SUM_DRAWS.add(w.draws);
                SUM_LIST.add(w.lists);
            }
            MEASURED.add(1);
        }
    });
}

#[derive(Default)]
pub(crate) struct Table {
    pub(crate) listed: u32,
    pub(crate) singles: u64,
    pub(crate) batched: u64,
    pub(crate) unwritten_twins: u64,
    pub(crate) calls: u64,
    pub(crate) ns: u64,
}

impl Table {
    pub(crate) fn report(self) {
        TABLES.add(1);
        CALLS.add(self.calls);
        SINGLE_COPIES.add(self.singles);
        BATCHED_DESCRIPTORS.add(self.batched);
        UNWRITTEN_TWINS.add(self.unwritten_twins);
        COPY_NS.add(self.ns);
        if self.listed >= 2 {
            MULTI.add(1);
            MULTI_CALLS.add(self.calls);
            MULTI_NS.add(self.ns);
        }
    }
}

pub(crate) fn report() {
    let frames = FRAMES.take().max(1) as f64;
    let count = |c: &Counter| c.take() as f64 / frames;
    let ms = |c: &Counter| count(c) / 1e6;
    let unwritten_twins = UNWRITTEN_TWINS.take();
    let workers = WORKERS.0.load(Relaxed).max(1) as f64;
    let [slots, locks, ns, publish, kept, wait, skipped]: [f64; 7] = std::array::from_fn(|i| RETIREMENT.iter().map(|p| count(&p.0[i])).sum());
    tracing::info!("Resource retirements per frame: slots={slots:.1} producer_mutex_locks={locks:.1} acquire_ms={:.5} channel_send_ms={:.5} keep_ref_locks={kept:.1} keep_ref_acquire_ms={:.5} keep_ref_lock_skips={skipped:.1} list_translate_mcycles={:.4} frames={frames}", ns / 1e6, publish / 1e6, wait / 1e6, count(&LIST_CYCLES) / 1e6);
    let probes: [f64; 5] = std::array::from_fn(|i| PROBES.iter().map(|p| count(&p.0[i])).sum());
    tracing::info!("Recording per frame: span_ms={:.4} max_busy_ms={:.4} sum_busy_ms={:.4} long_list_ms={:.4} submit_wait_ms={:.4} lists_max={:.2} lists_mean={:.2} draws_max={:.2} draws_mean={:.2} covered={:.3} workers={workers} lookups={:.1} hits={:.1} collisions={:.1} stale={:.1} first={:.1} dead={:.1} frames={frames}",
        ms(&SPAN), ms(&MAX_BUSY), ms(&SUM_BUSY), ms(&LONG_LIST), ms(&SUBMIT_WAIT),
        count(&MAX_LIST), count(&SUM_LIST) / workers, count(&MAX_DRAWS), count(&SUM_DRAWS) / workers,
        count(&MEASURED), probes.iter().sum::<f64>(), probes[0], probes[1], probes[2], probes[3], probes[4]);
    tracing::info!(
        "CPU counts per frame: checks={:.2} dirty={:.2} check_ms={:.5} locks={:.2} wait_ms={:.5} hold_ms={:.5} requests={:.2} misses={:.2} larger={:.2} created={:.2} create_ms={:.5} freed={:.2} free_ms={:.5} tables={:.2} multi={:.2} calls={:.2} copy_ms={:.5} multi_calls={:.2} multi_ms={:.5} singles={:.2} batched={:.2} unwritten_twins={unwritten_twins} frames={frames}",
        count(&CHECKS),
        count(&DIRTY),
        ms(&CHECK_NS),
        count(&LOCKS),
        ms(&WAIT_NS),
        ms(&HOLD_NS),
        count(&REQUESTS),
        count(&MISSES),
        count(&LARGER),
        count(&CREATED),
        ms(&CREATE_NS),
        count(&FREED),
        ms(&FREE_NS),
        count(&TABLES),
        count(&MULTI),
        count(&CALLS),
        ms(&COPY_NS),
        count(&MULTI_CALLS),
        ms(&MULTI_NS),
        count(&SINGLE_COPIES),
        count(&BATCHED_DESCRIPTORS)
    );
    tracing::info!(
        "Write watch per frame: asks={:.2} ask_work_ms={:.4} ask_kernel_ms={:.4} ask_mcycles={:.4} ask_gww_calls={:.2} ask_gww_mb={:.2} ask_req_mb={:.2} ask_dirty4k={:.1} ask_refused={:.2} all_gww_calls={:.2} all_gww_mb={:.2} all_gww_ms={:.4} all_dirty4k={:.1} all_refused={:.2} frames={frames}",
        count(&ASK_CALLS),
        ms(&ASK_WORK_NS),
        ms(&ASK_KERNEL_NS),
        count(&ASK_CYCLES) / 1e6,
        count(&ASK_GWW_CALLS),
        count(&ASK_GWW_KIB) / 1024.0,
        count(&ASK_REQ_KIB) / 1024.0,
        count(&ASK_GWW_DIRTY4K),
        count(&ASK_GWW_REFUSED),
        count(&ALL_GWW_CALLS),
        count(&ALL_GWW_KIB) / 1024.0,
        ms(&ALL_GWW_NS),
        count(&ALL_GWW_DIRTY4K),
        count(&ALL_GWW_REFUSED)
    );
}

pub(crate) mod wall;
