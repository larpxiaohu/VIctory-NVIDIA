//! The memory system calls of ours that take the process's address-space
//! lock (reserving, mapping, unmapping, splitting and joining placeholders,
//! committing, the title's own frees and protection changes): one that takes
//! long is said, after it returns and, while it has not, every few seconds by
//! a watcher thread, so that a stall of the card at the same moment can be
//! checked against it. Upstream's whole-PC hang (their issue #3765) was one
//! such call, 27 s in the system's address search, the graphics kernel
//! waiting on the same lock; a call that never returns is never said by a
//! line after it, hence the watcher.
//!
//! Not every such call of the process is timed: the GPU side's (write
//! watch, guards, its own reservations) and the section views' rarer maps
//! and unmaps are not. No line is not proof that no call was in the system.
//!
//! Always on, log lines only. Per call: two clock reads, two
//! compare-and-swap or stores to take a free slot and two stores of its
//! address and bytes, one store to give it back (tens of nanoseconds against
//! the microseconds of the call itself); the watcher wakes once a second and
//! reads 32 words. A line, written only for a call of [`LONG`] or more,
//! keeps the thread's last error, which is the caller's to ask for.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Once};
use std::time::{Duration, Instant};

/// A call that takes this long is said when it returns; one in the system
/// this long is said by the watcher.
pub(super) const LONG: Duration = Duration::from_millis(250);

/// The watcher says a call still in the system again after this long.
const AGAIN: Duration = Duration::from_secs(5);

/// What a call does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum What {
    /// `XMemVirtualAlloc`'s reservation (and commit) of title memory.
    Reserve = 1,
    /// `MapViewOfFile3` of physical pages over a placeholder.
    Map = 2,
    /// `UnmapViewOfFile2`, the view back to a placeholder.
    Unmap = 3,
    /// `VirtualFree` that cuts a placeholder in two.
    Split = 4,
    /// `VirtualFree` that joins placeholders (coalescing).
    Join = 5,
    /// `VirtualAlloc` committing section pages a view shows.
    Commit = 6,
    /// The title's own `VirtualFree` (and `XMemFreeDefault`'s).
    TitleFree = 7,
    /// The title's own `VirtualProtect`.
    Protect = 8,
}

/// A slot's word while its call is being written into it: no kind reads
/// back from it ([`What::from_word`]).
const TAKEN: u64 = 0xff;

impl What {
    fn from_word(word: u64) -> Option<What> {
        Some(match word & 0xff {
            1 => What::Reserve,
            2 => What::Map,
            3 => What::Unmap,
            4 => What::Split,
            5 => What::Join,
            6 => What::Commit,
            7 => What::TitleFree,
            8 => What::Protect,
            _ => return None,
        })
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            What::Reserve => "reserve (XMemVirtualAlloc; at: the window's start when no address was given)",
            What::Map => "map physical pages (MapViewOfFile3)",
            What::Unmap => "unmap a view (UnmapViewOfFile2)",
            What::Split => "split a placeholder (VirtualFree)",
            What::Join => "join placeholders (VirtualFree, coalescing)",
            What::Commit => "commit section pages (VirtualAlloc)",
            What::TitleFree => "the title's VirtualFree",
            What::Protect => "the title's VirtualProtect",
        }
    }
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

const SLOTS: usize = 32;
/// Calls in the system now, one a slot: (milliseconds from [`EPOCH`] + 1)
/// << 8 | [`What`]; 0: a free slot; [`TAKEN`]: one being written. More calls
/// at once than slots go untracked by the watcher (still said after they
/// return).
static IN: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
/// Each slot's address and bytes, written before its word.
static AT: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static LEN: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

/// A call in the system, from [`begin`] to [`InCall::end`].
pub(super) struct InCall {
    started: Instant,
    slot: Option<usize>,
}

/// A call of `what` on `len` bytes at `at` begins now.
pub(super) fn begin(what: What, at: usize, len: usize) -> InCall {
    start();
    let started = Instant::now();
    let word = (started.saturating_duration_since(*EPOCH).as_millis() as u64 + 1) << 8 | what as u64;
    // Taken with a word no kind reads back from, then the address and bytes,
    // then the call's word: never read with the last call's address.
    let slot = if crate::fast::enabled() {
        let base = (crate::fast::thread_stripe() * 7) & (SLOTS - 1);
        (0..SLOTS).find_map(|off| {
            let i = (base + off) & (SLOTS - 1);
            // Read-before-CAS avoids bus lock contention across parallel mapping threads.
            (IN[i].load(Ordering::Relaxed) == 0
                && IN[i]
                    .compare_exchange(0, TAKEN, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok())
            .then_some(i)
        })
    } else {
        (0..SLOTS).find(|&i| IN[i].compare_exchange(0, TAKEN, Ordering::Acquire, Ordering::Relaxed).is_ok())
    };
    if let Some(i) = slot {
        AT[i].store(at, Ordering::Relaxed);
        LEN[i].store(len, Ordering::Relaxed);
        IN[i].store(word, Ordering::Release);
    }
    InCall { started, slot }
}

impl InCall {
    /// The call returned: how long it took.
    pub(super) fn end(self) -> Duration {
        self.started.elapsed()
    }
}

impl Drop for InCall {
    fn drop(&mut self) {
        if let Some(i) = self.slot {
            IN[i].store(0, Ordering::Release);
        }
    }
}

/// Runs `f`, a call of `what` on `len` bytes at `at`, and says it if it took
/// [`LONG`] or more; how long it took, with what it returned.
pub(super) fn timed<T>(what: What, at: usize, len: usize, f: impl FnOnce() -> T) -> (T, Duration) {
    let call = begin(what, at, len);
    let done = f();
    let took = call.end();
    if took >= LONG {
        said_long(what, at, len, took);
    }
    (done, took)
}

/// The line for a call that took long, once it returned. The call's error is
/// the caller's to ask for after it (the title's `VirtualFree`): kept across
/// the line, which can set it (stderr asks `GetConsoleMode` first, which a
/// pipe refuses).
pub(super) fn said_long(what: What, at: usize, len: usize, took: Duration) {
    keeping_last_error(|| {
        tracing::warn!(
            ms = took.as_millis() as u64,
            call = what.name(),
            at = format_args!("{at:#x}"),
            len,
            "a memory call took long (it held or waited for the process's address space; the card's work can wait on it)"
        );
    });
}

/// Runs `f` (a log line) and gives the thread back the last error it had.
pub(super) fn keeping_last_error(f: impl FnOnce()) {
    // SAFETY: plain calls.
    let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    f();
    // SAFETY: as above.
    unsafe { windows_sys::Win32::Foundation::SetLastError(error) };
}

/// Starts the watcher, once: from the module's registration, before the
/// title's images attach (so their thread-attach code does not run on it),
/// and from the first timed call should that come first. Once a second,
/// every call in the system [`LONG`] or more is said, again every [`AGAIN`]
/// while it stays there. Of several said at once, the one in longest is the
/// likely holder of the lock; the others wait for it.
pub(super) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        victory_gpu::card_stall_watcher(describe);
        let _ = std::thread::Builder::new().name("victory-memory-calls".into()).spawn(|| {
            // (A first line: its formatting memory is ready before a stuck
            // call holds the lock a later allocation would wait for.)
            tracing::info!("memory calls watched: one in the system 250 ms or more is said");
            let mut told = [(0u64, Duration::ZERO); SLOTS];
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let now = EPOCH.elapsed();
                WOKE.store(now.as_millis() as u64 + 1, Ordering::Relaxed);
                for (i, told) in told.iter_mut().enumerate() {
                    if let Some((word, what, at, len, inside)) = still_in(i, now)
                        && inside >= LONG
                        && (told.0 != word || inside >= told.1 + AGAIN)
                    {
                        *told = (word, inside);
                        tracing::warn!(
                            secs = format_args!("{:.1}", inside.as_secs_f64()),
                            call = what.name(),
                            at = format_args!("{at:#x}"),
                            len,
                            "a memory call is still in the system (it holds or waits for the process's address space; the card's work can wait on it)"
                        );
                    }
                }
            }
        });
    });
}

/// When the watcher last woke: (milliseconds from [`EPOCH`] + 1), or 0.
static WOKE: AtomicU64 = AtomicU64::new(0);

/// The watcher's state in one line, for the evidence written at a card
/// stall: when it last woke, and every call of ours in the system now, the
/// longest in first (reads only; no lock).
fn describe() -> String {
    let now = EPOCH.elapsed();
    let woke = WOKE.load(Ordering::Relaxed);
    let mut calls: Vec<_> = (0..SLOTS).filter_map(|i| still_in(i, now)).collect();
    calls.sort_by_key(|c| std::cmp::Reverse(c.4));
    describe_with(woke.checked_sub(1).map(|w| now.saturating_sub(Duration::from_millis(w))), &calls)
}

fn describe_with(since_woke: Option<Duration>, calls: &[(u64, What, usize, usize, Duration)]) -> String {
    let mut text = match since_woke {
        Some(d) => format!("woke {:.1} s ago", d.as_secs_f64()),
        None => "has not woken yet".to_string(),
    };
    if calls.is_empty() {
        text.push_str("; no memory call of ours in the system");
    }
    for (_, what, at, len, inside) in calls {
        text.push_str(&format!("; in the system {:.1} s: {} at {at:#x}, {len} bytes", inside.as_secs_f64(), what.name()));
    }
    text
}

/// Slot `i`'s call, if one is in the system: its word, what, where, how many
/// bytes, how long it has been there by `now` (from [`EPOCH`]).
fn still_in(i: usize, now: Duration) -> Option<(u64, What, usize, usize, Duration)> {
    let word = IN[i].load(Ordering::Acquire);
    let what = What::from_word(word)?;
    let (at, len) = (AT[i].load(Ordering::Relaxed), LEN[i].load(Ordering::Relaxed));
    // Given back and taken again in between: its address may be the next
    // call's.
    if IN[i].load(Ordering::Acquire) != word {
        return None;
    }
    let began = Duration::from_millis((word >> 8) - 1);
    Some((word, what, at, len, now.saturating_sub(began)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call is in a slot of its own while it runs, said by the watcher's
    /// reading with what it is, where and since when; its slot is free once
    /// it returns.
    #[test]
    fn a_call_is_seen_while_it_runs_and_not_after() {
        // (The title's free: no other test's call is one.)
        let call = begin(What::TitleFree, 0x1234_0000, 0x2_0000);
        let i = call.slot.expect("a free slot");
        let word = IN[i].load(Ordering::Relaxed);
        let (seen, what, at, len, inside) = still_in(i, EPOCH.elapsed() + Duration::from_secs(3)).expect("in the system");
        assert_eq!(seen, word);
        assert_eq!((what, at, len), (What::TitleFree, 0x1234_0000, 0x2_0000));
        assert!(inside >= Duration::from_secs(2), "{inside:?}");
        let took = call.end();
        assert!(took < Duration::from_secs(5));
        assert_ne!(IN[i].load(Ordering::Relaxed), word, "its slot given back");
    }

    /// A slot being written is not read as a call.
    #[test]
    fn a_slot_being_taken_is_not_a_call() {
        assert_eq!(What::from_word(TAKEN), None);
    }

    /// `timed` hands back what the call returned.
    #[test]
    fn a_timed_call_returns_what_the_call_did() {
        let (done, took) = timed(What::Commit, 0, 0, || 7);
        assert_eq!(done, 7);
        assert!(took < LONG);
    }

    /// The last error the call left is the one the caller finds after a line.
    #[test]
    fn a_line_keeps_the_last_error() {
        // SAFETY: plain calls.
        unsafe { windows_sys::Win32::Foundation::SetLastError(1234) };
        keeping_last_error(|| {
            // SAFETY: as above.
            unsafe { windows_sys::Win32::Foundation::SetLastError(6) };
        });
        // SAFETY: as above.
        assert_eq!(unsafe { windows_sys::Win32::Foundation::GetLastError() }, 1234);
    }

    #[test]
    fn every_kind_reads_back_from_its_word() {
        for what in [
            What::Reserve,
            What::Map,
            What::Unmap,
            What::Split,
            What::Join,
            What::Commit,
            What::TitleFree,
            What::Protect,
        ] {
            assert_eq!(What::from_word(5 << 8 | what as u64), Some(what));
        }
        assert_eq!(What::from_word(0), None);
    }

    /// The line the card stall's evidence carries.
    #[test]
    fn the_watcher_describes_itself() {
        assert_eq!(describe_with(None, &[]), "has not woken yet; no memory call of ours in the system");
        let calls = [(1 << 8 | 2, What::Map, 0x1000, 4096, Duration::from_millis(12_300))];
        assert_eq!(
            describe_with(Some(Duration::from_millis(400)), &calls),
            "woke 0.4 s ago; in the system 12.3 s: map physical pages (MapViewOfFile3) at 0x1000, 4096 bytes"
        );
    }
}
