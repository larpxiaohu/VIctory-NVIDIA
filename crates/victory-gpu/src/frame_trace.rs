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
}

impl Ring {
    fn new(capacity: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(capacity),
            capacity,
            evicted: None,
            frames: Vec::new(),
        }
    }

    fn push(&mut self, stamp: Stamp) {
        if self.recent.len() == self.capacity {
            let old = self.recent.pop_front().unwrap().at;
            self.evicted = Some(self.evicted.map_or(old, |previous| previous.max(old)));
        }
        self.recent.push_back(stamp);
    }

    fn snapshot(&mut self, end: Instant, frame: u64) -> Option<(Vec<Stamp>, bool)> {
        if self.frames.len() == 20 || self.frames.contains(&frame) {
            return None;
        }
        self.frames.push(frame);
        let within = |at| {
            end.checked_duration_since(at)
                .is_some_and(|d| d <= Duration::from_secs(2))
        };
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
        ring()
            .lock()
            .unwrap()
            .push(stamp(Instant::now(), event, key, value));
    }
}

pub(crate) fn refresh(start: Instant, bytes: u64) {
    if enabled() {
        let now = Instant::now();
        ring().lock().unwrap().push(stamp(
            now,
            "copy.end",
            bytes,
            (now - start).as_micros() as u64,
        ));
    }
}

pub(crate) fn meter(now: Instant, interval: Duration, frame: u64) {
    if !enabled() {
        return;
    }
    let mut ring = ring().lock().unwrap();
    ring.push(stamp(now, "meter", frame, 0));
    if interval < Duration::from_millis(300) {
        return;
    }
    let Some((mut events, truncated)) = ring.snapshot(now, frame) else {
        return;
    };
    drop(ring);
    // Format outside the presenter and ring locks. At most twenty snapshots per process.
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
        let (s, truncated) = r.snapshot(now + Duration::from_secs(2), 4).unwrap();
        assert!(truncated);
        assert_eq!(s.iter().map(|s| s.key).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(
            r.snapshot(now + Duration::from_secs(4), 5).unwrap().0.len(),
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
        assert_eq!(r.snapshot(now, 1).unwrap().0.len(), 32);
        assert!(r.snapshot(now, 1).is_none());
        for i in 2..=20 {
            assert!(r.snapshot(now, i).is_some());
        }
        assert!(r.snapshot(now, 21).is_none());
    }
}
