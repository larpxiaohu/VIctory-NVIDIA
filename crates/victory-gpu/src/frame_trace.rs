//! Rolling CPU-side trace. Time and thread IDs come from the same process on all paths.
use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRAME_TRACE").is_some_and(|v| v == "1"))
}

/// Per-refresh phase totals. Worker times and nested phases can overlap.
pub(crate) mod refresh_probe {
    use std::{cell::Cell, time::Instant};
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Phase {
        Pending,
        Copied,
        Ranged,
        RangeHold,
        JournalRead,
        JournalWrite,
        GuardLock,
        Watch,
        Kernel,
        Guard,
        Materialize,
        Parts,
        Take,
        Known,
        Untracked,
        Mapped,
        Query,
        SoftRead,
        PlainRead,
        KeptLock,
        DirtyLock,
        TouchedLock,
        LandingLock,
    }
    use Phase::*;
    const PHASES: [Phase; 23] = [
        Pending,
        Copied,
        Ranged,
        RangeHold,
        JournalRead,
        JournalWrite,
        GuardLock,
        Watch,
        Kernel,
        Guard,
        Materialize,
        Parts,
        Take,
        Known,
        Untracked,
        Mapped,
        Query,
        SoftRead,
        PlainRead,
        KeptLock,
        DirtyLock,
        TouchedLock,
        LandingLock,
    ];
    #[derive(Clone, Copy, Default)]
    pub(crate) struct Stats([[u64; 3]; PHASES.len()]);
    thread_local! { static CURRENT: Cell<Option<Stats>> = const { Cell::new(None) }; }
    pub(crate) fn active() -> bool {
        super::enabled() && CURRENT.with(|s| s.get().is_some())
    }
    pub(crate) fn measure<T>(phase: Phase, bytes: usize, f: impl FnOnce() -> T) -> T {
        if !active() {
            return f();
        }
        let start = Instant::now();
        let result = f();
        CURRENT.with(|s| {
            let mut t = s.get().unwrap();
            let v = &mut t.0[phase as usize];
            v[0] += 1;
            v[1] += start.elapsed().as_nanos() as u64;
            v[2] += bytes as u64;
            s.set(Some(t));
        });
        result
    }
    pub(crate) fn collect<T>(f: impl FnOnce() -> T) -> (T, Stats) {
        CURRENT.with(|s| {
            let previous = s.replace(Some(Stats::default()));
            let result = f();
            (result, s.replace(previous).unwrap())
        })
    }
    impl Stats {
        pub(crate) fn merge(&mut self, other: Self) {
            for (a, b) in self.0.iter_mut().flatten().zip(other.0.iter().flatten()) {
                *a += b;
            }
        }
        pub(crate) fn include(self) {
            CURRENT.with(|s| {
                if let Some(mut t) = s.get() {
                    t.merge(self);
                    s.set(Some(t));
                }
            });
        }
        pub(crate) fn report(self, us: u64, from: usize, to: usize, copied: usize) {
            if us < 50_000 {
                return;
            }
            use std::fmt::Write;
            let mut detail = String::new();
            for p in PHASES {
                let [calls, ns, bytes] = self.0[p as usize];
                if calls != 0 {
                    let _ = write!(detail, " {p:?}={calls}/{}/{bytes}", ns / 1000);
                }
            }
            tracing::info!(us, from, to, copied, %detail, "slow copy refresh (calls/us/bytes)");
        }
    }
    #[test]
    fn nested_worker_totals_are_merged_once() {
        let (_, totals) = collect(|| {
            let (_, worker) = collect(|| {
                let mut t = Stats::default();
                t.0[Known as usize] = [2, 10_000, 4096];
                t.include();
            });
            worker.include();
        });
        assert_eq!(totals.0[Known as usize], [2, 10_000, 4096]);
        assert!(CURRENT.with(|s| s.get().is_none()));
    }
}

#[derive(Clone, Copy)]
struct Stamp {
    at: Instant,
    thread: ThreadId,
    event: &'static str,
    key: u64,
    value: u64,
}

struct Ring {
    recent: VecDeque<Stamp>,
    capacity: usize,
    evicted: Option<Instant>,
    frames: Vec<u64>,
    previous_interval: Duration,
}

impl Ring {
    fn new(capacity: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(capacity),
            capacity,
            evicted: None,
            frames: Vec::new(),
            previous_interval: Duration::ZERO,
        }
    }

    fn push(&mut self, stamp: Stamp) {
        if self.recent.len() == self.capacity {
            let old = self.recent.pop_front().unwrap().at;
            self.evicted = Some(self.evicted.map_or(old, |previous| previous.max(old)));
        }
        self.recent.push_back(stamp);
    }

    fn snapshot(
        &mut self,
        end: Instant,
        frame: u64,
        window: Duration,
        limit: usize,
    ) -> Option<(Vec<Stamp>, bool)> {
        if self.frames.len() >= limit || self.frames.contains(&frame) {
            return None;
        }
        self.frames.push(frame);
        let within = |at| end.checked_duration_since(at).is_some_and(|d| d <= window);
        Some((
            self.recent
                .iter()
                .filter(|s| within(s.at))
                .copied()
                .collect(),
            self.evicted.is_some_and(within),
        ))
    }
}

fn ring() -> &'static Mutex<Ring> {
    static RING: OnceLock<Mutex<Ring>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(Ring::new(65536)))
}

fn lock_ring(ring: &Mutex<Ring>) -> std::sync::MutexGuard<'_, Ring> {
    ring.lock().unwrap_or_else(|e| e.into_inner())
}

fn stamp(at: Instant, event: &'static str, key: u64, value: u64) -> Stamp {
    Stamp {
        at,
        thread: std::thread::current().id(),
        event,
        key,
        value,
    }
}

pub(crate) fn mark(event: &'static str, key: u64, value: u64) {
    if enabled() {
        lock_ring(ring()).push(stamp(Instant::now(), event, key, value));
    }
}

pub(crate) fn refresh(start: Instant, bytes: u64) {
    if enabled() {
        let now = Instant::now();
        lock_ring(ring()).push(stamp(
            now,
            "copy.end",
            bytes,
            (now - start).as_micros() as u64,
        ));
    }
}

fn threshold() -> Duration {
    static THRESHOLD: OnceLock<Duration> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        let ms = std::env::var("VICTORY_FRAME_TRACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(300);
        Duration::from_millis(ms)
    })
}

pub(crate) fn detailed() -> bool {
    enabled() && threshold() < Duration::from_millis(300)
}

pub(crate) fn meter(now: Instant, interval: Duration, frame: u64) {
    if !enabled() {
        return;
    }
    let mut ring = lock_ring(ring());
    ring.push(stamp(now, "meter", frame, 0));
    let threshold = threshold();
    let previous = std::mem::replace(&mut ring.previous_interval, interval);
    if interval < threshold {
        return;
    }
    let (window, limit) = if threshold < Duration::from_millis(300) {
        (interval.saturating_add(previous), 200)
    } else {
        (Duration::from_secs(2), 20)
    };
    let Some((mut events, truncated)) = ring.snapshot(now, frame, window, limit) else {
        return;
    };
    drop(ring);
    // Format outside the presenter and ring locks.
    let _ = std::thread::Builder::new()
        .name("frame-trace-log".into())
        .spawn(move || {
            events.sort_by_key(|s| s.at);
            let count = events.len();
            tracing::info!(
                "frame-trace frame={frame} interval_us={} events={count} truncated={truncated}",
                interval.as_micros()
            );
            for chunk in events.chunks(96) {
                let mut rows = String::new();
                for s in chunk {
                    let _ = write!(
                        rows,
                        "{}:{:?}:{}:{}:{} ",
                        (now - s.at).as_micros(),
                        s.thread,
                        s.event,
                        s.key,
                        s.value
                    );
                }
                tracing::info!("frame-trace rows={frame} {rows}");
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrap_and_window() {
        let now = Instant::now();
        let mut r = Ring::new(2);
        for i in 0..3 {
            r.push(stamp(now + Duration::from_secs(i), "test", i, 0));
        }
        let (s, truncated) = r
            .snapshot(now + Duration::from_secs(2), 4, Duration::from_secs(2), 20)
            .unwrap();
        assert!(truncated);
        assert_eq!(s.iter().map(|s| s.key).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(
            r.snapshot(now + Duration::from_secs(4), 5, Duration::from_secs(2), 20)
                .unwrap()
                .0
                .len(),
            1
        );
    }

    #[test]
    fn concurrent_writers_and_one_dump_per_frame() {
        let r = Mutex::new(Ring::new(32));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for i in 0..8 {
                        r.lock()
                            .unwrap()
                            .push(stamp(Instant::now(), "writer", i, 0));
                    }
                });
            }
        });
        let mut r = r.into_inner().unwrap();
        let now = Instant::now();
        assert_eq!(
            r.snapshot(now, 1, Duration::from_secs(2), 20)
                .unwrap()
                .0
                .len(),
            32
        );
        assert!(r.snapshot(now, 1, Duration::from_secs(2), 20).is_none());
        for i in 2..=20 {
            assert!(r.snapshot(now, i, Duration::from_secs(2), 20).is_some());
        }
        assert!(r.snapshot(now, 21, Duration::from_secs(2), 20).is_none());
    }

    #[test]
    fn poisoned_ring_lock_recovers() {
        let r = Mutex::new(Ring::new(4));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = lock_ring(&r);
            panic!("poison ring lock");
        }));
        assert!(r.is_poisoned());
        let now = Instant::now();
        lock_ring(&r).push(stamp(now, "after", 1, 2));
        let (events, truncated) = lock_ring(&r)
            .snapshot(now, 1, Duration::from_secs(1), 20)
            .unwrap();
        assert!(!truncated);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].key, 1);
    }
}
