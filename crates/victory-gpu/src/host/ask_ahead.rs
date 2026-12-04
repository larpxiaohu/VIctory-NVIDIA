//! `VICTORY_ASK_AHEAD=1` (off; with `VICTORY_ASK_FIRST=1`): the next
//! submission's write-watch asking is made while this one ends.
//!
//! With `VICTORY_ASK_FIRST` the asking begins as a submission takes the
//! lock; its head start is the planning of steps done on the card, ~0.17 ms,
//! against a ~0.2 ms asking (p90 0.6-0.84), so a third of the preparings
//! still wait for it. Here, when a submission's refreshes are done, the next
//! one (the first in the line, whose lists are known and whose waits are
//! behind it) has its asking made on the thread kept for the askings
//! (`crate::watch::ask_pending`), which no one is answered from until that
//! submission takes the lock and picks it up (`crate::watch::pending_install`).
//!
//! Why it is exact (the asking's own rule: what the submission reads was
//! written before it was given to us, and the asking is made after that):
//! - the asking is made only for the line's first entry, a submission with
//!   no wait before it in the line (what is behind a wait is written by the
//!   time the wait is met), not while a wait was gone past unmet lately;
//! - it is picked up only by that submission ([`take`]: no submission took
//!   the lock in between, the entry being done is that one, as long as it
//!   was), and only when the submission is sent ahead (`late`);
//! - what lands meanwhile is noted in the journal after its bytes are in
//!   (`crate::watch::notes_on`), as are our own writes (`watch::wrote`);
//!   other threads' askings note what they find at numbers above it;
//! - flights waited for or settled at the lock: asked again, whole;
//! - parts taken along with it after the asking (joins), whose data may be
//!   written later: their ranges asked again, though held
//!   (`crate::watch::ask_forced`); the rest of what it does not hold, as
//!   with `VICTORY_ASK_FIRST` (`crate::watch::ask_more`).
//!
//! `VICTORY_ASK_AHEAD_LANDED=redo`: an asking made ahead is not used if
//! anything landed since it was posted (the notes make that unneeded).
//! Changes no order of work sent to the card: only which bytes refreshes
//! hold.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Batch, HostList};

/// Whether a submission's end posts the next one's asking (`VICTORY_ASK_AHEAD`,
/// switchable during a run where the build has `VICTORY_AB`: what is posted
/// is picked up or dropped either way; the landings' notes go with
/// `VICTORY_ASK_FIRST`, read once).
pub(super) fn on() -> bool {
    crate::watch::first() && (crate::watch::watch_fast() || crate::asked_for!("VICTORY_ASK_AHEAD"))
}

/// Current landing counter (for queued-submission carry-over with `redo`).
pub(super) fn landings_now() -> u64 {
    LANDINGS.load(Ordering::Acquire)
}

/// `VICTORY_ASK_AHEAD_LANDED=redo`: not used after a landing ([`LANDINGS`]).
fn redo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_AHEAD_LANDED").is_some_and(|v| v == "redo"))
}

/// Submissions that took the submission lock.
static LOCKED: AtomicU64 = AtomicU64::new(0);

/// Just after the submission lock is taken: this submission's count.
pub(super) fn locked() -> u64 {
    LOCKED.fetch_add(1, Ordering::AcqRel) + 1
}

/// Flights landed (or settled): bumped where they land, after the last
/// byte they put into title memory and before the line forgets what they
/// write.
static LANDINGS: AtomicU64 = AtomicU64::new(0);

/// A landing is done putting bytes into title memory.
pub(super) fn landed() {
    LANDINGS.fetch_add(1, Ordering::Release);
}

/// Saved per-copy spans computed by `post` under `VICTORY_WATCH_FAST=1`,
/// handed directly into the next submission's `Batch` to avoid re-walking.
pub(super) type SavedSpans = (Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>, super::ByCopy<usize>);

/// An asking posted for the next submission, on the thread that posted it.
pub(super) struct Posted {
    /// [`locked`] of the submission that posted it.
    after: u64,
    /// The line's number of the entry it was made for, and its lists.
    number: u64,
    lists: usize,
    landings: u64,
    asking: crate::watch::AskedFirst,
    /// Under `VICTORY_WATCH_FAST=1`: pre-computed spans for `lists` and the
    /// remaining ready-prefix entries that were already queued before this asking.
    saved_spans: Option<SavedSpans>,
    carry_ready: Vec<(u64, usize)>,
}

thread_local! {
    static POSTED: RefCell<Option<Posted>> = const { RefCell::new(None) };
    /// Reused scratch `Batch` for `ask_ahead::post` under `VICTORY_WATCH_FAST=1`.
    static POST_BATCH: RefCell<Batch> = RefCell::new(Batch::default());
}

/// Since the last frame line. See [`log`].
static STATS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
const POSTED_N: usize = 0;
/// 1..=5: not posted, by `crate::queue::NEXT_*` + 1.
const USED: usize = 6;
const DROPPED: usize = 7;
const NOT_LATE: usize = 8;
const REDONE_LANDED: usize = 9;
const REDONE_FLIGHTS: usize = 10;
const JOINED: usize = 11;
const JOINED_NS: usize = 12;
const WAITED_NS: usize = 13;
const MISSED: usize = 14;
const NOT_INSTALLED: usize = 15;
/// Nanoseconds of [`post`] (on the submitting thread, before the send).
const POST_NS: usize = 16;
/// Joined parts whose asking the kernel refused: all asked again, whole.
const FORCED_REFUSED: usize = 17;

/// At the end of submission `after`'s refreshes (its asking ended): the next
/// one's asking posted, if there is one to post for.
pub(super) fn post(after: u64, late: bool) {
    if !late || !on() || super::upcheck::on() {
        return;
    }
    let posting = std::time::Instant::now();
    post_now(after);
    STATS[POST_NS].fetch_add(posting.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn post_now(after: u64) {
    let (number, hosts) = match crate::queue::next_run() {
        Ok(next) => next,
        Err(why) => {
            STATS[1 + why.min(4)].fetch_add(1, Ordering::Relaxed);
            return;
        }
    };
    // SAFETY: `next_run`'s: the entry's host lists stay where they are until
    // this thread takes it from the line, after this submission.
    let runs: Vec<&HostList> = hosts.iter().map(|&h| unsafe { &*h }).collect();
    let ranges = spans(&runs);
    // (Read before the asking is made.)
    let landings = LANDINGS.load(Ordering::Acquire);
    let asking = crate::watch::ask_pending(after, ranges);
    POSTED.set(Some(Posted {
        after,
        number,
        lists: runs.len(),
        landings,
        asking,
        saved_spans: None,
        carry_ready: Vec::new(),
    }));
    STATS[POSTED_N].fetch_add(1, Ordering::Relaxed);
}

/// `VICTORY_WATCH_FAST=1`: ends submission `after`'s standing asking and
/// posts the next ready submission's asking on `victory-ask`, reusing the
/// current asking's `j.ahead` if the next entry was already queued in `Lane`
/// (`carry_ready`) before the current asking began.
pub(super) fn end_and_post_fast(after: u64, late: bool, carry_ready: &[(u64, usize)], carry_landings: u64) {
    if !late || !on() || super::upcheck::on() {
        crate::watch::ask_once_end();
        return;
    }
    let posting = std::time::Instant::now();
    let (number, hosts) = match crate::queue::next_run() {
        Ok(next) => next,
        Err(why) => {
            crate::watch::ask_once_end();
            STATS[1 + why.min(4)].fetch_add(1, Ordering::Relaxed);
            STATS[POST_NS].fetch_add(posting.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return;
        }
    };
    // SAFETY: `next_run`'s: the entry's host lists stay where they are until
    // this thread takes it from the line, after this submission.
    let runs: Vec<&HostList> = hosts.iter().map(|&h| unsafe { &*h }).collect();
    let (ranges, saved_spans) = POST_BATCH.with(|cell| {
        let mut batch = cell.borrow_mut();
        batch.copy_spans(&runs);
        let ranges: Vec<(usize, usize)> = batch.spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)).collect();
        let saved = (std::mem::take(&mut batch.spans), std::mem::take(&mut batch.spans_at));
        (ranges, saved)
    });
    let can_carry = carry_ready.iter().any(|&(n, len)| n == number && len == runs.len());
    let (asking, landings, next_carry) = if can_carry {
        if let Some(already_held) = crate::watch::ask_once_to_pending(after) {
            let asking = crate::watch::ask_pending_extend(after, &already_held, ranges);
            let next_carry: Vec<(u64, usize)> = carry_ready.iter().copied().filter(|&(n, _)| n != number).collect();
            (asking, carry_landings, next_carry)
        } else {
            let next_carry: Vec<(u64, usize)> = crate::queue::ready_runs_prefix().into_iter().filter(|&(n, _)| n != number).collect();
            let landings = LANDINGS.load(Ordering::Acquire);
            let asking = crate::watch::ask_pending(after, ranges);
            (asking, landings, next_carry)
        }
    } else {
        crate::watch::ask_once_end();
        let next_carry: Vec<(u64, usize)> = crate::queue::ready_runs_prefix().into_iter().filter(|&(n, _)| n != number).collect();
        let landings = LANDINGS.load(Ordering::Acquire);
        let asking = crate::watch::ask_pending(after, ranges);
        (asking, landings, next_carry)
    };
    POSTED.set(Some(Posted {
        after,
        number,
        lists: runs.len(),
        landings,
        asking,
        saved_spans: Some(saved_spans),
        carry_ready: next_carry,
    }));
    STATS[POSTED_N].fetch_add(1, Ordering::Relaxed);
    STATS[POST_NS].fetch_add(posting.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The ranges the refreshes of `runs` ask about (as a submission gathers
/// them, `Batch::copy_spans`).
fn spans(runs: &[&HostList]) -> Vec<(usize, usize)> {
    let mut batch = Batch::default();
    batch.copy_spans(runs);
    batch.spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)).collect()
}

/// Whether what was `posted` may be used by the submission that took the lock
/// as `locked`, doing the line's entry `going`, whose first part has `first`
/// lists, with `landings` landings so far: no submission took the lock in
/// between, the entry is the one it was made for, as long as it was then,
/// and (with `redo`) nothing landed since.
fn usable(posted: &Posted, locked: u64, going: u64, first: usize, landings: u64, redo: bool) -> Result<(), usize> {
    if locked != posted.after + 1 || going != posted.number || first != posted.lists {
        return Err(DROPPED);
    }
    if redo && landings != posted.landings {
        return Err(REDONE_LANDED);
    }
    Ok(())
}

/// An asking made ahead, picked up at the lock.
pub(super) struct Picked {
    after: u64,
    pub(super) lists: usize,
    asking: crate::watch::AskedFirst,
    pub(super) saved_spans: Option<SavedSpans>,
    pub(super) carry_ready: Vec<(u64, usize)>,
    pub(super) carry_landings: u64,
}

/// Just after the submission lock (`locked`): the asking posted for this
/// submission, if it is this one's and may be used. What was posted is
/// forgotten either way, and out of the journal if not used ([`drop_it`]).
pub(super) fn take(locked: u64, late: bool, runs: &[&HostList], parts: &[usize]) -> Option<Picked> {
    let posted = POSTED.take()?;
    if !late {
        STATS[NOT_LATE].fetch_add(1, Ordering::Relaxed);
        drop_it(posted.asking);
        return None;
    }
    let first = parts.first().copied().unwrap_or(runs.len());
    let landings = LANDINGS.load(Ordering::Acquire);
    if let Err(why) = usable(&posted, locked, crate::queue::going(), first, landings, redo()) {
        STATS[why].fetch_add(1, Ordering::Relaxed);
        drop_it(posted.asking);
        return None;
    }
    Some(Picked {
        after: posted.after,
        lists: posted.lists,
        asking: posted.asking,
        saved_spans: posted.saved_spans,
        carry_ready: posted.carry_ready,
        carry_landings: posted.landings,
    })
}

/// An asking made ahead that will not be used: once made, out of the
/// journal (it would make every write of ours a note until the next).
fn drop_it(asking: crate::watch::AskedFirst) {
    asking.wait();
    crate::watch::pending_drop();
}

/// Where the submission asked: the asking made ahead stands, if it may
/// (`again`: flights were waited for or settled since the lock, and it is
/// asked again, whole); the parts joined to the submission since are asked
/// again; and what it does not hold.
pub(super) fn pick_up(picked: Picked, again: bool, runs: &[&HostList], ranges: &[(usize, usize)]) {
    let waiting = std::time::Instant::now();
    picked.asking.wait();
    STATS[WAITED_NS].fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if again {
        STATS[REDONE_FLIGHTS].fetch_add(1, Ordering::Relaxed);
        crate::watch::pending_drop();
        crate::watch::ask_once(ranges);
        return;
    }
    let Some(_asked) = crate::watch::pending_install(picked.after) else {
        STATS[NOT_INSTALLED].fetch_add(1, Ordering::Relaxed);
        crate::watch::ask_once(ranges);
        return;
    };
    STATS[USED].fetch_add(1, Ordering::Relaxed);
    if runs.len() > picked.lists {
        let joining = std::time::Instant::now();
        let asked = crate::watch::ask_forced(&spans(&runs[picked.lists..]));
        STATS[JOINED].fetch_add(1, Ordering::Relaxed);
        STATS[JOINED_NS].fetch_add(joining.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !asked {
            // A joined range the kernel would not answer for alone, inside
            // one the asking holds: everything asked again.
            STATS[FORCED_REFUSED].fetch_add(1, Ordering::Relaxed);
            crate::watch::ask_once(ranges);
            return;
        }
    }
    crate::watch::ask_more(ranges);
    #[cfg(feature = "diagnostics")]
    if check() {
        STATS[MISSED].fetch_add(crate::watch::missed(ranges, _asked), Ordering::Relaxed);
    }
}

/// `VICTORY_WATCH_FAST=1` version of [`pick_up`]: avoids re-scanning all
/// submission ranges in `ask_more` when only `extra_ranges` (from `own.list()`
/// and joined lists) were added since `post`, and builds full ranges lazily
/// only on the rare fallback paths (`again`, `not_installed`, `forced_refused`,
/// or `!asking_kept()`).
pub(super) fn pick_up_fast(
    picked: Picked,
    again: bool,
    joined_ranges: &[(usize, usize)],
    own_ranges: &[(usize, usize)],
    mut full_ranges: impl FnMut() -> Vec<(usize, usize)>,
) -> bool {
    let waiting = std::time::Instant::now();
    picked.asking.wait();
    STATS[WAITED_NS].fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if again {
        STATS[REDONE_FLIGHTS].fetch_add(1, Ordering::Relaxed);
        crate::watch::pending_drop();
        crate::watch::ask_once(&full_ranges());
        return false;
    }
    let Some(_asked) = crate::watch::pending_install(picked.after) else {
        STATS[NOT_INSTALLED].fetch_add(1, Ordering::Relaxed);
        crate::watch::ask_once(&full_ranges());
        return false;
    };
    STATS[USED].fetch_add(1, Ordering::Relaxed);
    if !joined_ranges.is_empty() {
        let joining = std::time::Instant::now();
        let asked = crate::watch::ask_forced(joined_ranges);
        STATS[JOINED].fetch_add(1, Ordering::Relaxed);
        STATS[JOINED_NS].fetch_add(joining.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !asked {
            STATS[FORCED_REFUSED].fetch_add(1, Ordering::Relaxed);
            crate::watch::ask_once(&full_ranges());
            return false;
        }
    }
    if !crate::watch::asking_kept() {
        crate::watch::ask_more(&full_ranges());
    } else if !own_ranges.is_empty() || !joined_ranges.is_empty() {
        if joined_ranges.is_empty() {
            crate::watch::ask_more(own_ranges);
        } else if own_ranges.is_empty() {
            crate::watch::ask_more(joined_ranges);
        } else {
            let mut extra = Vec::with_capacity(own_ranges.len() + joined_ranges.len());
            extra.extend_from_slice(own_ranges);
            extra.extend_from_slice(joined_ranges);
            crate::watch::ask_more(&extra);
        }
    }
    #[cfg(feature = "diagnostics")]
    if check() {
        STATS[MISSED].fetch_add(crate::watch::missed(&full_ranges(), _asked), Ordering::Relaxed);
    }
    true
}

/// Diagnostics, `VICTORY_ASK_AHEAD_CHECK=1`: at each pickup, the pages of
/// the submission's ranges written since the asking made ahead and not in
/// the journal above it are counted (the kernel asked without a reset).
/// Title writes to parts of a range the lists do not read count too.
#[cfg(feature = "diagnostics")]
fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_AHEAD_CHECK").is_some_and(|v| v == "1"))
}

/// The frame line's: posted, not posted by reason, used, dropped, redone,
/// joined parts asked again, the waits at pickup.
pub(super) fn log(frames: f64) {
    let n: [f64; 18] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "the next submission's asking made ahead, per frame (VICTORY_ASK_AHEAD=1): posted {:.1}; not posted: not our thread {:.1}, \
         a wait gone past {:.1}, the line busy {:.1}, nothing next {:.1}, next no submission {:.1}; used {:.1}; dropped {:.1}, \
         not sent ahead {:.1}, not installed {:.1}; asked again whole after flights {:.1}, after a landing {:.1}; joined parts \
         asked again {:.1} ({:.3} ms, refused so all asked again {:.1}); posting {:.3} ms; waiting for it at pickup {:.3} ms; pages missed (VICTORY_ASK_AHEAD_CHECK) {:.1}",
        n[POSTED_N],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[USED],
        n[DROPPED],
        n[NOT_LATE],
        n[NOT_INSTALLED],
        n[REDONE_FLIGHTS],
        n[REDONE_LANDED],
        n[JOINED],
        n[JOINED_NS] / 1e6,
        n[FORCED_REFUSED],
        n[POST_NS] / 1e6,
        n[WAITED_NS] / 1e6,
        n[MISSED],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn posted(after: u64, number: u64, lists: usize, landings: u64) -> Posted {
        Posted {
            after,
            number,
            lists,
            landings,
            asking: crate::watch::ask_pending(0, Vec::new()),
            saved_spans: None,
            carry_ready: Vec::new(),
        }
    }

    /// An asking made ahead is used only by the submission it was made for:
    /// the next to take the lock, doing that entry, as long as it was.
    #[test]
    fn an_asking_made_ahead_is_used_only_by_its_submission() {
        let _one = crate::watch::one_submission();
        let p = posted(10, 7, 3, 5);
        assert_eq!(usable(&p, 11, 7, 3, 5, false), Ok(()));
        // Another submission took the lock in between.
        assert_eq!(usable(&p, 12, 7, 3, 5, false), Err(DROPPED));
        // Another entry, or the same with other lists first.
        assert_eq!(usable(&p, 11, 8, 3, 5, false), Err(DROPPED));
        assert_eq!(usable(&p, 11, 7, 2, 5, false), Err(DROPPED));
        // Not on our thread.
        assert_eq!(usable(&p, 11, u64::MAX, 3, 5, false), Err(DROPPED));
        p.asking.wait();
        let _ = crate::watch::pending_install(u64::MAX);
    }

    /// With `redo`, a landing since the post (counted before the line
    /// forgets what it writes) makes it unused; without, it does not.
    #[test]
    fn redo_drops_an_asking_after_a_landing() {
        let _one = crate::watch::one_submission();
        let p = posted(10, 7, 3, 5);
        assert_eq!(usable(&p, 11, 7, 3, 6, true), Err(REDONE_LANDED));
        assert_eq!(usable(&p, 11, 7, 3, 6, false), Ok(()));
        assert_eq!(usable(&p, 11, 7, 3, 5, true), Ok(()));
        let before = LANDINGS.load(Ordering::Acquire);
        landed();
        assert!(LANDINGS.load(Ordering::Acquire) > before);
        p.asking.wait();
        let _ = crate::watch::pending_install(u64::MAX);
    }
}
