//! Uploads of textures picked by index put in the order lists are submitted,
//! not the order they were translated (`VICTORY_THIN_UPLOAD_ORDER=1`, off when
//! unset, with thin lists, `crate::list::thin`).
//!
//! Ported from Darner (`623f176` by cafe, `3c8469c`/`de6a20f` by
//! Darner contributors, GPL-3.0-or-later).
//!
//! With thin lists our threads translate lists out of the order they are
//! submitted. The texture pass (`crate::draw::State::heap_textures` and
//! `heap_textures_par` under `VICTORY_TEXPAR=1`) takes a slot out of the queue
//! of due slots and may write its descriptor at once, while the upload into the
//! host copy it points at waits for the pass's own list's prelude at submission
//! ([`super::prelude_uploads`]). A list translated after the pass but submitted
//! before the pass's list finds the slot not due, reads it by index, and
//! samples a host copy whose upload has not run yet: a frame of black skin, a
//! poster with no alpha, or a black virtual texture tile when the terrain
//! writer (`PS_VirtualTextureWrite`) bakes it.
//!
//! So the uploads a texture pass records are also put in a queue here, and
//! each submission first claims what is queued, in front of its own uploads
//! ([`take`]). A pass holds an [`Open`] guard from before it takes slots out of
//! the queue until it ends; each pass is numbered as it opens, a list notes
//! [`opened`] at its close, and [`take`] waits (at most [`wait_limit`]) for
//! passes numbered up to the largest note among the submission's lists. Why
//! that is enough: a list can only skip a slot after some pass took it out;
//! that pass opened its guard before; the list closed after recording all its
//! reads of slots by index; so at its submission the pass's number is at most
//! the list's mark, is waited for, and its upload is claimed ahead of the list.
//!
//! The wait has a limit, because a pass may block on what only the thread
//! that submits lets go (room for staging, the admission of a texture pass,
//! `ahead::listed`'s wait): what such a pass records later is claimed by the
//! next submission, or by its own list (counted as timeouts).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::PreludeUpload;

/// Pure switch parse: `"1"` always on, `"rt"` on only under `VICTORY_HW_RT=1`,
/// off when unset or anything else.
fn wanted_for_with_rt(value: Option<&OsStr>, hw_rt: bool) -> bool {
    value.is_some_and(|v| v == "1" || (hw_rt && v.eq_ignore_ascii_case("rt")))
}

/// Pure switch parse without RT context: off unless explicitly `"1"`.
#[cfg(test)]
fn wanted_for(value: Option<&OsStr>) -> bool {
    wanted_for_with_rt(value, false)
}

/// Whether `VICTORY_THIN_UPLOAD_ORDER` is asked (`=1`, or `=rt` under
/// `VICTORY_HW_RT=1`; off when unset; thin lists or not).
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted_for_with_rt(
            std::env::var_os("VICTORY_THIN_UPLOAD_ORDER").as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// Whether uploads recorded by texture passes are claimed at the next
/// submission ([`take`]): asked, and lists are thin.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && crate::list::thin::on();
        if on {
            tracing::info!(
                limit_us = wait_limit().as_micros() as u64,
                "thin lists: uploads recorded by texture passes are claimed by the next submission, ahead of its lists \
                 (VICTORY_THIN_UPLOAD_ORDER=1)"
            );
        }
        on
    })
}

/// How long a submission waits at most for the texture passes it may depend
/// on (`VICTORY_THIN_UPLOAD_WAIT_US`; unset: paced 2–3 ms via
/// [`paced_wait_limit_for`] so a pass blocked on staging/residency or
/// `victory-submit` itself never stalls a frame past 50 ms).
pub(crate) fn wait_limit() -> Duration {
    static US: OnceLock<Option<u64>> = OnceLock::new();
    let set = *US.get_or_init(|| std::env::var("VICTORY_THIN_UPLOAD_WAIT_US").ok().and_then(|v| v.trim().parse().ok()));
    match set {
        Some(us) => Duration::from_micros(us),
        None => paced_wait_limit_for(crate::host::METER_FPS_TENTHS.load(Relaxed)),
    }
}

/// Legacy two-frame wait limit helper (50–200 ms). Kept for reference/tests;
/// live submissions use [`paced_wait_limit_for`] unless overridden by
/// `VICTORY_THIN_UPLOAD_WAIT_US`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn wait_limit_for(fps_tenths: u32) -> Duration {
    const FLOOR_US: u64 = 50_000;
    const CAP_US: u64 = 200_000;
    let two_frames = if fps_tenths == 0 { 0 } else { 2 * 10_000_000 / u64::from(fps_tenths) };
    Duration::from_micros(two_frames.clamp(FLOOR_US, CAP_US))
}

/// Stutter-bounded wait limit when `VICTORY_THIN_UPLOAD_WAIT_US` is unset:
/// 1/12 of a frame clamped to `[2_000, 3_000]` us (2–3 ms). Fast texture passes
/// still finish in time for their uploads to hoist ahead of the draw list,
/// while a pass blocked on `MakeResident`, staging growth, or `ahead::listed`
/// can never stall `victory-submit` for 15–75+ ms.
pub(crate) fn paced_wait_limit_for(fps_tenths: u32) -> Duration {
    const FLOOR_US: u64 = 2_000;
    const CAP_US: u64 = 3_000;
    let twelfth_frame = if fps_tenths == 0 { 0 } else { 10_000_000 / (12 * u64::from(fps_tenths)) };
    Duration::from_micros(twelfth_frame.clamp(FLOOR_US, CAP_US))
}

thread_local! {
    /// Guards this thread holds: a [`Hoist::take_before`] on it does not wait
    /// for itself.
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Open passes and passes that already hit the wait limit once (subsequent
/// submissions skip waiting on a stalled pass until it drops, avoiding back-to-
/// back timeout spikes in the same frame while still claiming its queued items).
struct LivePasses {
    open: std::collections::BTreeSet<u64>,
    stalled: std::collections::BTreeSet<u64>,
}

impl LivePasses {
    const fn new() -> Self {
        Self {
            open: std::collections::BTreeSet::new(),
            stalled: std::collections::BTreeSet::new(),
        }
    }

    fn has_active_up_to(&self, before: u64) -> bool {
        self.open.range(..=before).any(|n| !self.stalled.contains(n))
    }

    fn mark_stalled_up_to(&mut self, before: u64) {
        for &n in self.open.range(..=before) {
            self.stalled.insert(n);
        }
    }
}

/// A queue of items and per-pass numbers of open passes for
/// [`Hoist::take_before`].
pub(crate) struct Hoist<T> {
    queue: Mutex<Vec<T>>,
    /// Passes opened so far, and the numbers of those still open
    /// ([`Hoist::take_before`]).
    opened: AtomicU64,
    live: Mutex<LivePasses>,
    ended: Condvar,
}

/// What [`Hoist::take_before`] found.
pub(crate) struct Taken<T> {
    pub(crate) items: Vec<T>,
    pub(crate) waited: Duration,
    /// Passes up to `before` were still open at the limit.
    pub(crate) timed_out: bool,
}

/// An open pass, tracked until dropped.
pub(crate) struct Open<'a, T> {
    hoist: &'a Hoist<T>,
    /// Counted in this thread's [`HELD`].
    held: bool,
    /// Its number among the passes opened ([`Hoist::opened`]).
    number: u64,
}

impl<T> Hoist<T> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: Mutex::new(Vec::new()),
            opened: AtomicU64::new(0),
            live: Mutex::new(LivePasses::new()),
            ended: Condvar::new(),
        }
    }

    /// How many passes were opened so far: a list that closes now read
    /// slots only those may have taken out ([`Hoist::take_before`]).
    pub(crate) fn opened(&self) -> u64 {
        self.opened.load(SeqCst)
    }

    /// Opens a pass on this thread.
    pub(crate) fn open(&self) -> Open<'_, T> {
        // (Live before it is counted: whoever sees the count finds it.)
        let number = {
            let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
            let number = self.opened.load(SeqCst) + 1;
            live.open.insert(number);
            self.opened.store(number, SeqCst);
            number
        };
        HELD.set(HELD.get() + 1);
        Open { hoist: self, held: true, number }
    }

    pub(crate) fn push(&self, item: T) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    }

    /// Waits at most `limit` for the passes numbered up to `before` (as
    /// [`Hoist::opened`] gave it) to end, and takes what is queued. Passes
    /// opened later are not waited for; passes that already timed out once are
    /// not waited on again until they end; what they queue goes to a later take.
    pub(crate) fn take_before(&self, before: u64, limit: Duration) -> Taken<T> {
        let started = Instant::now();
        let mut timed_out = false;
        let mut waited = Duration::ZERO;
        if HELD.get() == 0 && before > 0 {
            let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
            while live.has_active_up_to(before) {
                waited = started.elapsed().max(Duration::from_micros(1));
                let left = limit.saturating_sub(started.elapsed());
                if left.is_zero() {
                    live.mark_stalled_up_to(before);
                    timed_out = true;
                    break;
                }
                live = self.ended.wait_timeout(live, left).unwrap_or_else(|e| e.into_inner()).0;
                waited = started.elapsed().max(Duration::from_micros(1));
            }
        }
        let items = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|e| e.into_inner()));
        Taken { items, waited, timed_out }
    }
}

impl<T> Drop for Open<'_, T> {
    fn drop(&mut self) {
        if self.held {
            HELD.set(HELD.get().saturating_sub(1));
        }
        {
            let mut live = self.hoist.live.lock().unwrap_or_else(|e| e.into_inner());
            live.open.remove(&self.number);
            live.stalled.remove(&self.number);
        }
        self.hoist.ended.notify_all();
    }
}

static HOISTED: Hoist<PreludeUpload> = Hoist::new();

/// Counts since the last five-second line: pushed, claimed by a submission
/// through here, found with nothing to claim, claimed already when their own
/// list came to them, claimed again by their own list (changed since), takes
/// that waited, wait µs, longest wait µs, timeouts.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Taken by a texture pass before it takes slots out of the due queue, held
/// until it ends.
pub(crate) fn open() -> Open<'static, PreludeUpload> {
    HOISTED.open()
}

/// An upload a texture pass recorded on its list.
pub(crate) fn push(upload: PreludeUpload) {
    STATS[0].fetch_add(1, Relaxed);
    HOISTED.push(upload);
}

/// How many texture passes were opened so far (a list's mark at its close).
pub(crate) fn opened() -> u64 {
    HOISTED.opened()
}

/// At a submission, before its first list's uploads: the uploads recorded
/// by the passes that may have taken out a slot its lists read, those
/// opened before the last of them closed (`before`, [`opened`] then).
pub(crate) fn take(before: u64) -> Vec<PreludeUpload> {
    let taken = HOISTED.take_before(before, wait_limit());
    let us = taken.waited.as_micros() as u64;
    if us > 0 {
        STATS[5].fetch_add(1, Relaxed);
        STATS[6].fetch_add(us, Relaxed);
        STATS[7].fetch_max(us, Relaxed);
    }
    STATS[8].fetch_add(u64::from(taken.timed_out), Relaxed);
    taken.items
}

/// Computes the `before` watermark for a submission's title lists: the maximum
/// `upload_mark` recorded at close (`None` means not closed through
/// `HostList::close`, so wait for all open passes via `u64::MAX`).
pub(crate) fn submission_before(marks: impl IntoIterator<Item = Option<u64>>) -> u64 {
    marks.into_iter().map(|m| m.unwrap_or(u64::MAX)).max().unwrap_or(0)
}

/// Of the uploads [`take`] gave, `claimed` were claimed and `idle` had
/// nothing to upload.
pub(crate) fn claimed(claimed: usize, idle: usize) {
    STATS[1].fetch_add(claimed as u64, Relaxed);
    STATS[2].fetch_add(idle as u64, Relaxed);
}

/// An upload claimed through here, come to by its own list: `again` if
/// that claimed it once more.
pub(crate) fn own_list(again: bool) {
    STATS[if again { 4 } else { 3 }].fetch_add(1, Relaxed);
}

/// The five-second line (when on).
pub(crate) fn line() {
    if !on() {
        return;
    }
    let [pushed, moved, idle, skipped, again, waits, wait_us, longest, timeouts] =
        STATS.each_ref().map(|s| s.swap(0, Relaxed));
    tracing::info!(
        "thin upload order: {pushed} uploads from texture passes queued, {moved} claimed ahead by a submission ({idle} had \
         nothing to upload), {skipped} then skipped by their own list ({again} uploaded again); waited for passes {waits} \
         times, {wait_us} us in all, longest {longest} us, {timeouts} timeouts"
    );
}

#[cfg(test)]
mod faces_fix_hoist_tests {
    use super::*;
    use std::sync::Arc;

    /// Off when unset or anything other than `"1"`.
    #[test]
    fn switch_defaults_off_when_unset() {
        assert!(!wanted_for(None));
        assert!(!wanted_for(Some(OsStr::new(""))));
        assert!(!wanted_for(Some(OsStr::new("0"))));
        assert!(wanted_for(Some(OsStr::new("1"))));
    }

    /// The wait's limit: 50 ms at usual frame rates, two frames on slow ones, at most 200 ms.
    #[test]
    fn the_wait_limit_grows_with_slow_frames() {
        assert_eq!(wait_limit_for(0), Duration::from_millis(50));
        assert_eq!(wait_limit_for(600), Duration::from_millis(50));
        assert_eq!(wait_limit_for(100), Duration::from_millis(200));
        assert_eq!(wait_limit_for(80), Duration::from_millis(200));
        assert_eq!(wait_limit_for(250), Duration::from_millis(80));
    }

    /// With no pass open a take_before does not wait, and drains the queue.
    #[test]
    fn take_before_drains_without_waiting() {
        let hoist = Hoist::<u32>::new();
        hoist.push(1);
        hoist.push(2);
        let taken = hoist.take_before(hoist.opened(), Duration::from_secs(5));
        assert_eq!(taken.items, vec![1, 2]);
        assert!(!taken.timed_out);
        assert_eq!(taken.waited, Duration::ZERO);
        assert!(hoist.take_before(0, Duration::ZERO).items.is_empty());
    }

    /// A take before a mark waits for the passes opened up to it, not for
    /// one opened after it.
    #[test]
    fn take_before_waits_only_for_passes_opened_before_the_mark() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let (opened_tx, opened_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let early = {
            let hoist = hoist.clone();
            std::thread::spawn(move || {
                let open = hoist.open();
                opened_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(40));
                hoist.push(1);
                drop(open);
                // A later pass, open until told.
                let late = hoist.open();
                opened_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                hoist.push(2);
                drop(late);
            })
        };
        opened_rx.recv().unwrap();
        let mark = hoist.opened();
        assert_eq!(mark, 1);
        let taken = hoist.take_before(mark, Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![1]);
        assert!(taken.waited >= Duration::from_millis(15));

        // Second pass opened after `mark`: take_before(mark) must not wait for it.
        opened_rx.recv().unwrap();
        assert_eq!(hoist.opened(), 2);
        let fast = hoist.take_before(mark, Duration::from_secs(5));
        assert!(!fast.timed_out);
        assert_eq!(fast.waited, Duration::ZERO);

        go_tx.send(()).unwrap();
        early.join().unwrap();
        let rest = hoist.take_before(hoist.opened(), Duration::from_secs(5));
        assert_eq!(rest.items, vec![2]);
    }

    /// A pass that runs past the wait limit ends with `timed_out = true` without
    /// deadlocking, and its late item is still claimed by the next submission.
    #[test]
    fn take_before_times_out_when_pass_stalls() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let (opened_tx, opened_rx) = std::sync::mpsc::channel();
        let (end_tx, end_rx) = std::sync::mpsc::channel::<()>();
        let stalled = {
            let hoist = hoist.clone();
            std::thread::spawn(move || {
                let open = hoist.open();
                opened_tx.send(()).unwrap();
                end_rx.recv().unwrap();
                hoist.push(99);
                drop(open);
            })
        };
        opened_rx.recv().unwrap();
        let taken = hoist.take_before(hoist.opened(), Duration::from_millis(25));
        assert!(taken.timed_out);
        assert!(taken.items.is_empty());

        end_tx.send(()).unwrap();
        stalled.join().unwrap();
        let next = hoist.take_before(hoist.opened(), Duration::from_secs(1));
        assert!(!next.timed_out);
        assert_eq!(next.items, vec![99]);
    }

    /// A thread holding an open pass never waits on itself.
    #[test]
    fn take_inside_a_pass_does_not_wait_for_itself() {
        let hoist = Hoist::<u32>::new();
        let _open = hoist.open();
        hoist.push(7);
        let taken = hoist.take_before(hoist.opened(), Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![7]);
    }

    /// Out-of-order thin lists: list B (sampling a face/skin texture) translates
    /// after list A's texture pass dequeued its texture slot, closes with mark >= 1,
    /// and submits BEFORE list A. List B's submission must wait for A's texture
    /// pass and claim A's upload ahead of B's own uploads.
    #[test]
    fn out_of_order_thin_list_claims_dependent_upload_before_itself() {
        let hoist = Arc::new(Hoist::<&'static str>::new());
        let (slot_dequeued_tx, slot_dequeued_rx) = std::sync::mpsc::channel();

        let worker_a = {
            let hoist = hoist.clone();
            std::thread::spawn(move || {
                let pass = hoist.open();
                slot_dequeued_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(40));
                hoist.push("face_skin_upload");
                drop(pass);
            })
        };

        slot_dequeued_rx.recv().unwrap();
        let list_b_mark = Some(hoist.opened());
        let before = submission_before([list_b_mark]);
        assert_eq!(before, 1);

        let taken = hoist.take_before(before, Duration::from_secs(5));
        assert!(!taken.timed_out);
        let mut prelude_order = taken.items;
        prelude_order.push("list_b_own_upload");
        assert_eq!(prelude_order, vec!["face_skin_upload", "list_b_own_upload"]);

        worker_a.join().unwrap();
    }

    /// Multiple concurrent texture passes opened before a thin list closed must
    /// all finish before its submission, while a pass opened after close does not
    /// stall the submission.
    #[test]
    fn submission_before_merges_list_marks_and_waits_for_all_earlier_passes() {
        assert_eq!(submission_before([]), 0);
        assert_eq!(submission_before([Some(2), Some(5), Some(3)]), 5);
        assert_eq!(submission_before([Some(2), None]), u64::MAX);

        let hoist = Arc::new(Hoist::<u32>::new());
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        let (tx3, rx3) = std::sync::mpsc::channel();
        let (release3_tx, release3_rx) = std::sync::mpsc::channel::<()>();

        let p1 = {
            let h = hoist.clone();
            std::thread::spawn(move || {
                let g = h.open();
                tx1.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(30));
                h.push(10);
                drop(g);
            })
        };
        let p2 = {
            let h = hoist.clone();
            std::thread::spawn(move || {
                let g = h.open();
                tx2.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(50));
                h.push(20);
                drop(g);
            })
        };
        rx1.recv().unwrap();
        rx2.recv().unwrap();
        let list_a_mark = Some(1);
        let list_b_mark = Some(hoist.opened());
        assert_eq!(list_b_mark, Some(2));

        let p3 = {
            let h = hoist.clone();
            std::thread::spawn(move || {
                let g = h.open();
                tx3.send(()).unwrap();
                release3_rx.recv().unwrap();
                h.push(30);
                drop(g);
            })
        };
        rx3.recv().unwrap();

        let before = submission_before([list_a_mark, list_b_mark]);
        assert_eq!(before, 2);
        let taken = hoist.take_before(before, Duration::from_secs(5));
        assert!(!taken.timed_out);
        let mut items = taken.items;
        items.sort_unstable();
        assert_eq!(items, vec![10, 20]);

        release3_tx.send(()).unwrap();
        p1.join().unwrap();
        p2.join().unwrap();
        p3.join().unwrap();

        let rest = hoist.take_before(hoist.opened(), Duration::from_secs(5));
        assert_eq!(rest.items, vec![30]);
    }

    #[test]
    fn zero_stutter_hoist_rt_switch_and_paced_limit() {
        assert!(!wanted_for_with_rt(None, false));
        assert!(!wanted_for_with_rt(None, true));
        assert!(!wanted_for_with_rt(Some(OsStr::new("0")), true));
        assert!(wanted_for_with_rt(Some(OsStr::new("1")), false));
        assert!(wanted_for_with_rt(Some(OsStr::new("1")), true));
        assert!(!wanted_for_with_rt(Some(OsStr::new("rt")), false));
        assert!(wanted_for_with_rt(Some(OsStr::new("rt")), true));
        assert!(wanted_for_with_rt(Some(OsStr::new("RT")), true));

        // Paced default limit stays strictly bounded to 2..=3 ms at every frame rate.
        assert_eq!(paced_wait_limit_for(0), Duration::from_millis(2));
        assert_eq!(paced_wait_limit_for(600), Duration::from_millis(2));
        assert_eq!(paced_wait_limit_for(400), Duration::from_micros(2083));
        assert_eq!(paced_wait_limit_for(270), Duration::from_millis(3));
        assert_eq!(paced_wait_limit_for(100), Duration::from_millis(3));
    }

    #[test]
    fn zero_stutter_hoist_skips_already_stalled_pass_while_waiting_on_new_passes() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let (stalled_open_tx, stalled_open_rx) = std::sync::mpsc::channel();
        let (stalled_end_tx, stalled_end_rx) = std::sync::mpsc::channel::<()>();
        let stalled = {
            let h = hoist.clone();
            std::thread::spawn(move || {
                let open = h.open();
                stalled_open_tx.send(()).unwrap();
                stalled_end_rx.recv().unwrap();
                h.push(11);
                drop(open);
            })
        };
        stalled_open_rx.recv().unwrap();
        let mark1 = hoist.opened();
        assert_eq!(mark1, 1);

        // First submission hits the wait cap and marks pass 1 stalled.
        let first = hoist.take_before(mark1, Duration::from_millis(15));
        assert!(first.timed_out);
        assert!(first.items.is_empty());

        // Second submission against the same stalled pass returns immediately (no repeated timeout).
        let t0 = Instant::now();
        let second = hoist.take_before(mark1, Duration::from_secs(2));
        assert!(!second.timed_out);
        assert_eq!(second.waited, Duration::ZERO);
        assert!(t0.elapsed() < Duration::from_millis(100));

        // A newer fast pass (pass 2) opened while pass 1 is still stalled is still waited for.
        let (fast_open_tx, fast_open_rx) = std::sync::mpsc::channel();
        let fast = {
            let h = hoist.clone();
            std::thread::spawn(move || {
                let open = h.open();
                fast_open_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(25));
                h.push(22);
                drop(open);
            })
        };
        fast_open_rx.recv().unwrap();
        let mark2 = hoist.opened();
        assert_eq!(mark2, 2);
        let third = hoist.take_before(mark2, Duration::from_secs(2));
        assert!(!third.timed_out);
        assert_eq!(third.items, vec![22]);
        fast.join().unwrap();

        // Once pass 1 finishes, its late upload is still claimed cleanly.
        stalled_end_tx.send(()).unwrap();
        stalled.join().unwrap();
        let fourth = hoist.take_before(hoist.opened(), Duration::from_secs(1));
        assert!(!fourth.timed_out);
        assert_eq!(fourth.items, vec![11]);
    }
}
