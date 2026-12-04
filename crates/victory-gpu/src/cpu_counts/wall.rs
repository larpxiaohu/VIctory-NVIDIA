//! Exclusive elapsed and on-CPU time between dequeued presents.
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    time::Instant,
};
use windows_sys::Win32::{
    Foundation::FILETIME,
    System::Threading::{GetCurrentThread, GetCurrentThreadId, GetThreadTimes},
};

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CLOCK: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct Returned {
    frame: u64,
    end: Instant,
    thread: u32,
    ticks: Option<u64>,
}
static TITLE: std::sync::Mutex<(std::time::Duration, Option<Returned>)> =
    std::sync::Mutex::new((std::time::Duration::ZERO, None));
static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) fn latest() -> u64 {
    FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct TitleReturn(pub u64);
impl Drop for TitleReturn {
    fn drop(&mut self) {
        let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some(previous) = title.1 {
            title.0 += now.duration_since(previous.end);
        }
        title.1 = Some(Returned {
            frame: self.0,
            end: now,
            thread: unsafe { GetCurrentThreadId() },
            ticks: cpu(),
        });
    }
}
pub(crate) fn arrival() {
    let mut guard = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Returned {
        frame,
        end,
        thread,
        ticks,
    }) = guard.1.take()
    {
        let arrived = Instant::now();
        guard.0 += arrived.duration_since(end);
        let cpu_ns = if thread == unsafe { GetCurrentThreadId() } {
            ticks.zip(cpu()).map(|(a, b)| b.saturating_sub(a) * 100)
        } else {
            None
        };
        drop(guard);
        tracing::info!(
            "Submit title after={} gap_ns={} same_thread_cpu_ns={:?}",
            frame,
            arrived.duration_since(end).as_nanos(),
            cpu_ns
        );
    }
}
fn title_total() -> std::time::Duration {
    let title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    title.0
        + title
            .1
            .map_or(std::time::Duration::ZERO, |returned| returned.end.elapsed())
}
pub(crate) struct TitleIdle(std::time::Duration);
pub(crate) fn title_idle() -> Option<TitleIdle> {
    ACTIVE.get().then(|| TitleIdle(title_total()))
}
impl Drop for TitleIdle {
    fn drop(&mut self) {
        let ns = (title_total() - self.0).as_nanos() as u64;
        CLOCK.with_borrow_mut(|state| state.as_mut().unwrap().title += ns);
    }
}

// Cumulative time the relay is inside its card fence wait. Snapshot at
// both ends of a submit wait to intersect the two intervals.
static RELAY: std::sync::Mutex<(std::time::Duration, Option<Instant>)> =
    std::sync::Mutex::new((std::time::Duration::ZERO, None));

pub(crate) struct RelayEvent;
pub(crate) fn relay_event() -> Option<RelayEvent> {
    if !super::enabled() {
        return None;
    }
    RELAY.lock().unwrap_or_else(|e| e.into_inner()).1 = Some(Instant::now());
    Some(RelayEvent)
}
impl Drop for RelayEvent {
    fn drop(&mut self) {
        let mut r = RELAY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(start) = r.1.take() {
            r.0 += start.elapsed();
        }
    }
}
fn relay_total() -> std::time::Duration {
    let r = RELAY.lock().unwrap_or_else(|e| e.into_inner());
    r.0 + r
        .1
        .map_or(std::time::Duration::ZERO, |start| start.elapsed())
}
pub(crate) struct Overlap(std::time::Duration);
pub(crate) fn overlap() -> Option<Overlap> {
    ACTIVE.get().then(|| Overlap(relay_total()))
}
impl Drop for Overlap {
    fn drop(&mut self) {
        let ns = (relay_total() - self.0).as_nanos() as u64;
        CLOCK.with_borrow_mut(|state| state.as_mut().unwrap().overlap += ns);
    }
}

fn cpu() -> Option<u64> {
    let mut times: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [created, ended, kernel, user] = &mut times;
    // The pseudo-handle names the calling thread. Times are 100 ns ticks.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), created, ended, kernel, user) };
    let ticks = |t: &FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    (ok != 0).then(|| ticks(kernel) + ticks(user))
}

pub(crate) fn cycles() -> Option<u64> {
    let mut count = 0;
    let ok = unsafe {
        windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(
            GetCurrentThread(),
            &mut count,
        )
    };
    (ok != 0).then_some(count)
}

struct Clock {
    frame_ticks: Option<u64>,
    transitions: u64,
    title: u64,
    overlap: u64,
    last: Instant,
    cycles: Option<u64>,
    site: &'static str,
    totals: BTreeMap<&'static str, [u64; 3]>,
}

impl Clock {
    fn change(&mut self, next: &'static str) -> &'static str {
        self.transitions += 1;
        let now = Instant::now();
        let count = cycles();
        let total = self.totals.entry(self.site).or_default();
        total[0] += now.duration_since(self.last).as_nanos() as u64;
        if let (Some(start), Some(end)) = (self.cycles, count) {
            total[1] += end.saturating_sub(start);
        } else {
            total[2] += 1;
        }
        self.last = now;
        self.cycles = count;
        std::mem::replace(&mut self.site, next)
    }
}

pub(crate) fn frame(frame: u64) {
    FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    CLOCK.with_borrow_mut(|state| {
        if let Some(clock) = state {
            clock.change("other");
            let ticks = cpu();
            let cpu_ns = ticks.zip(clock.frame_ticks).map(|(end,start)| end.saturating_sub(start) * 100);
            clock.frame_ticks = ticks;
            tracing::info!("Submit wall end={} relay_gpu_ns={} empty_title_ns={} changes={} cpu_ns={:?} [wall_ns,cycles,missing] {:?}", frame, clock.overlap, clock.title, clock.transitions, cpu_ns, clock.totals);
            clock.overlap = 0;
            clock.title = 0;
            clock.transitions = 0;
            clock.totals.clear();
        } else {
            let mut clock = Clock { transitions: 0, title: 0, overlap: 0, last: Instant::now(), frame_ticks: cpu(), cycles: cycles(), site: "other", totals: BTreeMap::new() };
            let start = Instant::now();
            for _ in 0..256 {
                clock.change("calibration");
                clock.change("other");
            }
            tracing::info!("Submit wall calibration: {} ns per timer pair (256 warm pairs)", start.elapsed().as_nanos() / 256);
            clock.totals.clear();
            clock.transitions = 0;
            clock.last = Instant::now();
            clock.frame_ticks = cpu();
            clock.cycles = cycles();
            *state = Some(clock);
            ACTIVE.set(true);
        }
    });
}

pub(crate) struct Span(Option<&'static str>);
pub(crate) fn span(site: &'static str) -> Span {
    Span(
        ACTIVE
            .get()
            .then(|| CLOCK.with_borrow_mut(|state| state.as_mut().unwrap().change(site))),
    )
}
impl Span {
    pub(crate) fn next(&mut self, site: &'static str) {
        if self.0.is_some() {
            CLOCK.with_borrow_mut(|state| state.as_mut().unwrap().change(site));
        }
    }
}
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(parent) = self.0 {
            CLOCK.with_borrow_mut(|state| state.as_mut().unwrap().change(parent));
        }
    }
}
