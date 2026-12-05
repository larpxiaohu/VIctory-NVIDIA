//! A log line for presents that go to Streamline with DLSS Frame Generation
//! on but without this frame's depth and motion vectors tagged (Streamline
//! then logs "Failed to find global tag" for each). Log only: nothing here
//! changes what is presented or sent to the card.
//!
//! Called on the rare paths alone (a frame token refused, an off refused
//! with frame generation still on, tags refused): a normal frame does not
//! reach it. At most one line a second, with how many such presents there
//! were since the line before.
//!
//! Also [`one_shown`]: a present with frame generation on that showed no
//! generated frame, from the state already read after every such present.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// One line a second at most: presents counted, and when the last line was
/// written (milliseconds since the start + 1; 0: never).
pub(crate) struct Limit {
    count: AtomicU64,
    last_ms: AtomicU64,
}

/// Milliseconds between two lines.
const EVERY_MS: u64 = 1_000;

impl Limit {
    pub(crate) const fn new() -> Self {
        Self { count: AtomicU64::new(0), last_ms: AtomicU64::new(0) }
    }

    /// Counts one present at `now_ms` (milliseconds since any fixed start);
    /// `Some(n)`: write a line now, for the `n` presents counted since the
    /// last one (this one among them).
    pub(crate) fn note(&self, now_ms: u64) -> Option<u64> {
        self.count.fetch_add(1, Relaxed);
        // (+1: a start at 0 ms is not "never".)
        let now = now_ms + 1;
        let last = self.last_ms.load(Relaxed);
        if last != 0 && now < last.saturating_add(EVERY_MS) {
            return None;
        }
        // One caller wins the second; the others' presents go to the next line.
        self.last_ms.compare_exchange(last, now, Relaxed, Relaxed).ok()?;
        Some(self.count.swap(0, Relaxed))
    }
}

static LIMIT: Limit = Limit::new();
static UNTAGGED_TOTAL: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A present of title frame `frame` goes out with frame generation on and
/// no depth or motion vectors tagged for it: `path` names the present path
/// (inline or on the present thread, a movie plane), `why` what left the
/// tags out.
pub(crate) fn untagged(frame: u64, path: &'static str, why: &str) {
    let total = UNTAGGED_TOTAL.fetch_add(1, Relaxed) + 1;
    if let Some(count) = LIMIT.note(now_ms()) {
        tracing::warn!(
            frame,
            path,
            why,
            count,
            total,
            "DLSS Frame Generation asked for a present without depth or motion vectors tagged (count: since the last such line)"
        );
    }
}

static ONE_SHOWN: Limit = Limit::new();
static ONE_SHOWN_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Cumulative generated-frame drop counts since startup: `(one_shown_total, untagged_total)`.
pub(crate) fn totals() -> (u64, u64) {
    (
        ONE_SHOWN_TOTAL.load(Relaxed),
        UNTAGGED_TOTAL.load(Relaxed),
    )
}

/// Present calls with frame generation in the system now (the inline path
/// and the present thread can both present), kept around the call itself by
/// [`super::present_called`] and [`super::present_returned`]: an atomic each,
/// no lock.
static PRESENTS_IN: AtomicU64 = AtomicU64::new(0);

/// A present call with frame generation begins (`true`) or has returned.
pub(crate) fn present_in(begins: bool) {
    if begins {
        PRESENTS_IN.fetch_add(1, Relaxed);
    } else {
        // (Never below 0.)
        let _ = PRESENTS_IN.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
    }
}

/// A present of title frame `frame` with frame generation on showed
/// `shown` frames (0 or 1: the generated one was skipped, as Streamline's
/// "will skip the present" does), by `slDLSSGGetState` read after it.
/// Called after the present returned: `presents_in` counts the present
/// calls of the other path still in the system.
pub(crate) fn one_shown(frame: u64, path: &'static str, shown: u32) {
    let total = ONE_SHOWN_TOTAL.fetch_add(1, Relaxed) + 1;
    if let Some(count) = ONE_SHOWN.note(now_ms()) {
        let thread = std::thread::current();
        // SAFETY: no arguments.
        #[cfg(windows)]
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        #[cfg(not(windows))]
        let tid = 0u32;
        tracing::warn!(
            frame,
            path,
            shown,
            tid,
            thread = thread.name().unwrap_or("unnamed"),
            presents_in = PRESENTS_IN.load(Relaxed),
            count,
            total,
            "DLSS Frame Generation: a present with it on showed no generated frame (count: since the last such line)"
        );
    }
}

/// The present path's name for the line: DLSS Frame Generation's present
/// inline on the submitting thread or on a thread of its own, and whether
/// the present holds a movie plane.
pub(crate) fn path(threaded: bool, video: bool) -> &'static str {
    match (threaded, video) {
        (false, false) => "DLSS-G inline present",
        (false, true) => "DLSS-G inline present, movie plane",
        (true, false) => "DLSS-G present thread",
        (true, true) => "DLSS-G present thread, movie plane",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_present_writes_a_line_at_once() {
        let limit = Limit::new();
        assert_eq!(limit.note(0), Some(1));
    }

    #[test]
    fn at_most_one_line_a_second_with_the_count_since_the_last() {
        let limit = Limit::new();
        assert_eq!(limit.note(5_000), Some(1));
        assert_eq!(limit.note(5_010), None);
        assert_eq!(limit.note(5_500), None);
        assert_eq!(limit.note(5_999), None);
        // A second after the last line: the three held back and this one.
        assert_eq!(limit.note(6_000), Some(4));
        assert_eq!(limit.note(6_001), None);
        // A long quiet: the next one is written at once, with the one held back.
        assert_eq!(limit.note(60_000), Some(2));
        assert_eq!(limit.note(61_000), Some(1));
    }

    #[test]
    fn threads_together_write_one_line_and_lose_no_count() {
        let limit = Limit::new();
        let lines: Vec<Option<u64>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8).map(|_| s.spawn(|| limit.note(100))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let written: Vec<u64> = lines.into_iter().flatten().collect();
        assert_eq!(written.len(), 1);
        // The ones counted after the line are written with the next.
        let after = limit.note(1_101).unwrap();
        assert_eq!(written[0] + after, 9);
    }

    #[test]
    fn presents_in_counts_calls_and_never_goes_below_zero() {
        // (The only test that touches the count.)
        present_in(false);
        assert_eq!(PRESENTS_IN.load(Relaxed), 0);
        present_in(true);
        present_in(true);
        assert_eq!(PRESENTS_IN.load(Relaxed), 2);
        present_in(false);
        present_in(false);
        present_in(false);
        assert_eq!(PRESENTS_IN.load(Relaxed), 0);
    }

    #[test]
    fn paths_are_named() {
        assert_eq!(path(false, false), "DLSS-G inline present");
        assert_eq!(path(true, true), "DLSS-G present thread, movie plane");
    }
}
