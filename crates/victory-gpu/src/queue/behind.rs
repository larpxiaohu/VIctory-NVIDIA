//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it is a queue's wait for a fence.
    fn waits(&self) -> bool {
        false
    }
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// A mark taken when an entry that runs is put in the line (by the thread
    /// that puts it, before the line's lock): the round of the heaps' records
    /// begun after that (`crate::heap_marks`). 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// For `VICTORY_PRESENT_OVERLAP=1` targeted recording-wake: returns the
    /// opaque token of the first unfinished recording in a folded `Ask`, if any.
    fn waiting_token(_ask: &Self::Ask) -> Option<usize> {
        None
    }
    /// Whether the specific recording identified by `token` in `ask` has
    /// finished (`SeqCst` read pairing with `thin::Recording::translated`).
    fn token_done(_ask: &Self::Ask, _token: usize) -> bool {
        false
    }
    /// Number of host lists if this item is a single `Job::Run` (for joined-part
    /// tracking under `VICTORY_WATCH_ASK_FAST=1`); `None` for other variants.
    fn run_list_count(&self) -> Option<usize> {
        None
    }
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Overlapped presents currently in flight on `victory-send`
    /// (`VICTORY_PRESENT_OVERLAP=1`): counted alongside `presents` in
    /// [`Lane::wait_presents`] so title-frame input latency matches the
    /// baseline inline-present path (zero extra queued frame).
    in_flight_shows: usize,
    /// Threads currently waiting on [`Lane::moved`], used to elide redundant
    /// `notify_all()` broadcasts when no waiter is parked.
    moved_waiters: u32,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
    /// Lock-free wake counter (`VICTORY_PRESENT_OVERLAP=1`): bumped without
    /// taking `self.state` while `victory-submit` is actively working.
    pending_wakes: AtomicU64,
    /// True while `victory-submit` is parked inside `self.work.wait*()`
    /// (Dekker-paired with `pending_wakes` via `SeqCst`).
    sleeping: AtomicBool,
    /// When parked on a single folded `Job::Lists` head under
    /// `VICTORY_PRESENT_OVERLAP=1`, holds the address of its first undone
    /// `Recording` (`0` = wake on any recording).
    waiting_recording: AtomicUsize,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                in_flight_shows: 0,
                moved_waiters: 0,
                floors: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
            pending_wakes: AtomicU64::new(0),
            sleeping: AtomicBool::new(false),
            waiting_recording: AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        let _wall = crate::cpu_counts::wall::span("queue lock");
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Whether `queue` has a wait for a fence in the line (met or not).
    pub(super) fn queue_waits(&self, queue: usize) -> bool {
        self.lock().items.iter().any(|e| e.queue == queue && e.what.waits())
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        self.wake_inner(crate::host::present_overlap_asked());
    }

    pub(super) fn wake_inner(&self, overlap: bool) {
        if overlap {
            self.pending_wakes.fetch_add(1, SeqCst);
            if !self.sleeping.load(SeqCst) {
                return;
            }
        }
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Targeted recording-completion wake (`VICTORY_PRESENT_OVERLAP=1`): skips
    /// both `LANE.state` lock and condvar wake when `victory-submit` is either
    /// not sleeping or parked specifically waiting on a different `Recording`.
    pub(super) fn wake_for_recording(&self, recording: usize) {
        self.wake_for_recording_inner(recording, crate::host::present_overlap_asked());
    }

    pub(super) fn wake_for_recording_inner(&self, recording: usize, overlap: bool) {
        if !overlap {
            self.wake_inner(false);
            return;
        }
        let target = self.waiting_recording.load(SeqCst);
        if target != 0 && target != recording {
            return;
        }
        self.pending_wakes.fetch_add(1, SeqCst);
        if !self.sleeping.load(SeqCst) {
            return;
        }
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Notes an overlapped present published onto `victory-send` so
    /// [`Lane::wait_presents`] preserves exact baseline input-frame backpressure.
    pub(super) fn show_queued(&self) {
        let mut state = self.lock();
        state.in_flight_shows += 1;
    }

    /// Notes an overlapped present finished on `victory-send` and wakes any
    /// title thread waiting in [`Lane::wait_presents`].
    pub(super) fn show_done(&self) {
        let notify = {
            let mut state = self.lock();
            state.in_flight_shows = state.in_flight_shows.saturating_sub(1);
            !crate::host::present_overlap_asked() || state.moved_waiters > 0
        };
        if notify {
            self.moved.notify_all();
        }
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        if state.served < ticket {
            state.moved_waiters += 1;
            while state.served < ticket {
                state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.moved_waiters -= 1;
        }
    }

    /// Waits until at most `most` presents are in the line (including any
    /// overlapped present currently executing on `victory-send`).
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        if state.presents + state.in_flight_shows <= most {
            return;
        }
        state.moved_waiters += 1;
        while state.presents + state.in_flight_shows > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.moved_waiters -= 1;
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        if !(state.runs > most && state.served < state.asked) {
            return;
        }
        state.moved_waiters += 1;
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.moved_waiters -= 1;
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        self.serve_inner(crate::host::present_overlap_asked())
    }

    fn serve_inner(&self, overlap: bool) -> ! {
        let measured = crate::cpu_counts::enabled();
        let mut blocked_lists = false;
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool, bool)> = Vec::with_capacity(8);
        let mut blocked_target: Option<(usize, W::Ask)> = None;
        let mut seen_wakes = if overlap { self.pending_wakes.load(Acquire) } else { 0 };
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if overlap {
                        let wakes_now = self.pending_wakes.load(SeqCst);
                        if wakes_now != seen_wakes {
                            seen_wakes = wakes_now;
                            break;
                        }
                        if blocked_lists
                            && let Some((token, ref ask)) = blocked_target
                        {
                            self.waiting_recording.store(token, SeqCst);
                            self.sleeping.store(true, SeqCst);
                            if W::token_done(ask, token) || self.pending_wakes.load(SeqCst) != seen_wakes {
                                self.sleeping.store(false, Release);
                                self.waiting_recording.store(0, Release);
                                seen_wakes = self.pending_wakes.load(Acquire);
                                break;
                            }
                        } else {
                            self.waiting_recording.store(0, SeqCst);
                            self.sleeping.store(true, SeqCst);
                            if self.pending_wakes.load(SeqCst) != seen_wakes {
                                self.sleeping.store(false, Release);
                                seen_wakes = self.pending_wakes.load(Acquire);
                                break;
                            }
                        }
                    }
                    if state.items.is_empty() {
                        let empty_start = crate::host::long_frames::enabled().then(Instant::now);
                        let _wall = crate::cpu_counts::wall::span("empty");
                        let _title = crate::cpu_counts::wall::title_idle();
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                        if overlap {
                            self.sleeping.store(false, Release);
                            self.waiting_recording.store(0, Release);
                            seen_wakes = self.pending_wakes.load(Acquire);
                        }
                        crate::host::long_frames::empty_title(empty_start);
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let waiting = (measured && blocked_lists).then(Instant::now);
                        let lf_wait = crate::host::long_frames::enabled().then(Instant::now);
                        let _wall = crate::cpu_counts::wall::span(if blocked_lists { "waiting for lists" } else { "queue predicate" });
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        if let Some(start) = waiting { crate::cpu_counts::SUBMIT_WAIT.elapsed(start); }
                        if blocked_lists {
                            crate::host::long_frames::waiting_for_lists(lf_wait);
                        } else {
                            crate::host::long_frames::queue_predicate(lf_wait);
                        }
                        state = back;
                        if overlap {
                            self.sleeping.store(false, Release);
                            self.waiting_recording.store(0, Release);
                            seen_wakes = self.pending_wakes.load(Acquire);
                        }
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                if overlap {
                    self.sleeping.store(false, Release);
                    self.waiting_recording.store(0, Release);
                    seen_wakes = self.pending_wakes.load(SeqCst);
                }
                (state.asked, state.next)
            };
            blocked_lists = false;
            blocked_target = None;
            while self.step_inner(limit, &mut blocked_lists, overlap, &mut heads, &mut blocked_target) {
                blocked_lists = false;
                blocked_target = None;
            }
            let notify = {
                let mut state = self.lock();
                state.served = state.served.max(asked);
                !overlap || state.moved_waiters > 0
            };
            if notify {
                self.moved.notify_all();
            }
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    #[cfg(test)]
    pub(super) fn look(&self, limit: u64) {
        let mut heads = Vec::new();
        let mut blocked_target = None;
        while self.step_inner(limit, &mut false, false, &mut heads, &mut blocked_target) {}
    }

    /// As [`Lane::look`], with explicit `overlap` mode for unit tests and
    /// microbenchmarks.
    #[cfg(test)]
    pub(super) fn look_overlap(&self, limit: u64, overlap: bool) {
        let mut heads = Vec::with_capacity(8);
        let mut blocked_target = None;
        while self.step_inner(limit, &mut false, overlap, &mut heads, &mut blocked_target) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let began = Instant::now();
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let parts = entry.what.unfold();
        STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step_inner(
        &self,
        limit: u64,
        blocked_lists: &mut bool,
        overlap: bool,
        heads: &mut Vec<(u64, usize, Option<W::Ask>, bool, bool)>,
        blocked_target: &mut Option<(usize, W::Ask)>,
    ) -> bool {
        // Each queue's first entry, oldest first.
        heads.clear();
        // How many of them stand for others not known yet.
        let mut folded_count: usize = 0;
        let mut single_folded_idx: usize = 0;
        let mut fast_entry: Option<Entry<W>> = None;
        {
            let mut state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    let ask = e.what.ask();
                    let shows = e.what.shows();
                    let is_folded = e.what.folded();
                    if is_folded {
                        folded_count += 1;
                        single_folded_idx = heads.len();
                    }
                    heads.push((e.number, e.queue, ask, shows, is_folded));
                }
            }
            if overlap
                && let Some((_, _, None, _, _)) = heads.first()
                && let Some(entry) = state.items.pop_front()
            {
                state.running = Some(entry.queue);
                fast_entry = Some(entry);
            }
        }
        let folded = folded_count > 0;
        let (mut entry, forced) = if let Some(entry) = fast_entry {
            (entry, false)
        } else {
            let Some((first, ..)) = heads.first() else {
                return false;
            };
            let first = *first;
            let ready = heads.iter().find(|(number, _, ask, shows, _)| match ask {
                Some(ask) => W::met(ask),
                // A present comes behind everything given before it.
                None => !shows || *number == first || !super::forces(),
            });
            match ready {
                Some(head) => {
                    let number = head.0;
                    let mut state = self.lock();
                    let Some(at) = state.items.iter().position(|e| e.number == number) else {
                        return false;
                    };
                    let Some(entry) = state.items.remove(at) else {
                        return false;
                    };
                    state.running = Some(entry.queue);
                    (entry, false)
                }
                None => {
                    // Nothing is free to run. With a present in the line the
                    // oldest goes on regardless: a wait is not kept across
                    // frames (`super::present`). (Not while there is work whose
                    // parts are not known: it may be what is waited for.)
                    if folded {
                        *blocked_lists = true;
                        if overlap
                            && folded_count == 1
                            && let Some(ask) = heads[single_folded_idx].2.take()
                            && let Some(token) = W::waiting_token(&ask)
                        {
                            *blocked_target = Some((token, ask));
                        }
                        return false;
                    }
                    let mut state = self.lock();
                    if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                        return false;
                    }
                    let Some(at) = state.items.iter().position(|e| e.number == first) else {
                        return false;
                    };
                    let Some(entry) = state.items.remove(at) else {
                        return false;
                    };
                    state.running = Some(entry.queue);
                    (entry, true)
                }
            }
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (`crate::heap_marks`).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let notify = {
                let mut state = self.lock();
                state.running = None;
                let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
                Self::unfold(&mut state, at, entry);
                !overlap || state.moved_waiters > 0
            };
            if notify {
                self.moved.notify_all();
            }
            return true;
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        let mut floor: Option<u64> = None;
        let track_parts = crate::watch::watch_ask_fast();
        if track_parts {
            GOING_PARTS.with(|cell| cell.borrow_mut().clear());
        }
        let mut passed_wait = false;
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                match at.and_then(|at| Some((at, state.items.remove(at)?))) {
                    Some(found) => Some(found),
                    None => {
                        if overlap {
                            floor = Some(state.floor(entry.queue));
                        }
                        None
                    }
                }
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                if overlap {
                    floor = Some(state.floor(entry.queue));
                }
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let has_ask = what.ask().is_some();
            let waits = has_ask && what.raises();
            let part_len = if track_parts { what.run_list_count() } else { None };
            match entry.what.take_along(what) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if has_ask {
                        passed_wait = true;
                    }
                    if track_parts
                        && run
                        && let Some(len) = part_len
                    {
                        GOING_PARTS.with(|cell| cell.borrow_mut().push((number, len, passed_wait)));
                    }
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    let mut state = self.lock();
                    state.items.insert(at, Entry { number, queue, what, mark: theirs });
                    if overlap {
                        floor = Some(state.floor(entry.queue));
                    }
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = floor.unwrap_or_else(|| self.lock().floor(entry.queue));
            entry.what.marked(mark.max(floor));
        }
        GOING.set(entry.number);
        if forced {
            FORCED_UNTIL.store(PRESENTS_GONE.load(Relaxed) + 2, Relaxed);
        }
        entry.what.go(forced);
        if track_parts {
            GOING_PARTS.with(|cell| cell.borrow_mut().clear());
        }
        let notify = {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
            !overlap || state.moved_waiters > 0
        };
        if notify {
            self.moved.notify_all();
        }
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission to the queue (its address) waits for a memory
    /// value.
    Value(usize, crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(usize, u64)>),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(_, wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        if crate::cpu_counts::enabled() {
            for recording in recordings.iter() { recording.report_workers(); }
        }
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, std::sync::atomic::Ordering::AcqRel);
        QUEUED.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        unfolded(&PER_QUEUE, queue, runs);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the line does what is before
        // the part behind the wait.)
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::heap_marks::on() {
            return true;
        }
        match self {
            Job::Value(_, wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::heap_marks::set_mark(mark);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn waiting_token(ask: &Ask) -> Option<usize> {
        let Ask::Lists(recordings) = ask else {
            return None;
        };
        recordings.iter().find(|r| !r.done()).map(|r| std::sync::Arc::as_ptr(r) as usize)
    }

    fn token_done(ask: &Ask, token: usize) -> bool {
        let Ask::Lists(recordings) = ask else {
            return false;
        };
        recordings
            .iter()
            .find(|r| std::sync::Arc::as_ptr(r) as usize == token)
            .is_none_or(|r| r.done_seqcst())
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn waits(&self) -> bool {
        matches!(self, Job::Wait(..))
    }

    fn run_list_count(&self) -> Option<usize> {
        match self {
            Job::Run(_, _, order) => Some(order.len()),
            _ => None,
        }
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (queue, count, lists, signals) = match self {
            Job::Run(queue, lists, order) => (*queue, 1, (&*lists, &*order), &[][..]),
            Job::Joined(queue, lists, order, parts, signals) => (*queue, 1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(_, wait) => {
                let met = wait.met();
                let ahead = !met && crate::host::late_met_known(wait) == Some(true);
                if !met && !ahead && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    return Err(next);
                }
                // Met by a flight in the air: on a queue of its own the
                // submission would wait for it.
                if ahead && crate::host::two_queues::on() && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    crate::host::two_queues::value_passed(queue, wait);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value && !signals.iter().any(|&(f, v)| f == fence && v >= value) {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most || lists.1.len() + runs.len() > most_lists || !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        let traced_job = if crate::frame_trace::detailed() {
            match &self {
                Job::Run(..) => Some("job.run"),
                Job::Joined(..) => Some("job.joined"),
                _ => None,
            }
        } else { None };
        if let Some(name) = traced_job {
            crate::frame_trace::mark(name, GOING.get(), 0);
        }
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Lists(..) => {}
            Job::Value(queue, wait) => {
                if !forced {
                    crate::host::two_queues::value_passed(queue, &wait);
                }
            }
            Job::Run(queue, lists, order) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                });
                QUEUED.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                ran(&PER_QUEUE, queue, 0);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                });
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, std::sync::atomic::Ordering::AcqRel);
                ran(&PER_QUEUE, queue, parts.len());
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if crate::cpu_counts::enabled() { crate::cpu_counts::wall::frame(shown.frame); crate::cpu_counts::present(); }
                crate::frame_trace::mark("present.dequeued", shown.frame, 0);
                PRESENTS_GONE.fetch_add(1, Relaxed);
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    let _wall = crate::cpu_counts::wall::span("present");
                    super::show_planes(&texture.texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
        if traced_job.is_some() {
            crate::frame_trace::mark("job.end", GOING.get(), 0);
        }
        // (The mark was this submission's alone.)
        crate::heap_marks::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

thread_local! {
    /// On our thread: the number of the entry being done ([`going`]).
    static GOING: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
    /// On our thread (`VICTORY_WATCH_ASK_FAST=1`): `(entry_number, list_count, passed_wait)`
    /// for each additional `Job::Run` joined onto the current submission via `take_along`.
    static GOING_PARTS: std::cell::RefCell<Vec<(u64, usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Presents done, and the count of them up to which a wait was not met at a
/// present lately (what its queue had behind it may be written later): the
/// frame that went on regardless, and the next.
static PRESENTS_GONE: AtomicU64 = AtomicU64::new(0);
static FORCED_UNTIL: AtomicU64 = AtomicU64::new(0);

/// On the thread that does what is in the line: the number of the entry it
/// is doing now (what it took along goes with it). Elsewhere `u64::MAX`.
pub(crate) fn going() -> u64 {
    if OURS.get() { GOING.get() } else { u64::MAX }
}

/// Snapshot of joined-part metadata `(entry_number, list_count, passed_wait)`
/// for the current submission on `victory-submit` (`VICTORY_WATCH_ASK_FAST=1`).
pub(crate) fn going_parts() -> Vec<(u64, usize, bool)> {
    if !OURS.get() {
        return Vec::new();
    }
    GOING_PARTS.with(|cell| cell.borrow().clone())
}

/// Why [`next_run`] gave nothing: not our thread; a wait not met at a
/// present lately; the line's lock busy; nothing in the line; the first in
/// it is not a submission whose lists are known (a wait, a present, lists
/// still being translated).
pub(crate) const NEXT_NOT_OURS: usize = 0;
pub(crate) const NEXT_FORCED: usize = 1;
pub(crate) const NEXT_BUSY: usize = 2;
pub(crate) const NEXT_EMPTY: usize = 3;
pub(crate) const NEXT_NOT_A_RUN: usize = 4;

/// On our thread, while it does a submission: the entry it does next, if
/// that is a submission whose lists are known, with its number and its host
/// lists in order. It is the first in the line (the oldest, ready: it waits
/// for nothing), and nobody but our thread takes from the line. Its host
/// lists stay where they are while it is in the line (what comes in moves
/// entries, not the lists they own), so they may be read until our thread
/// takes it. The line is looked at only if its lock is free at once (the
/// caller holds the submission lock): never waited for.
pub(crate) fn next_run() -> Result<(u64, Vec<*const crate::host::HostList>), usize> {
    if !OURS.get() {
        return Err(NEXT_NOT_OURS);
    }
    if PRESENTS_GONE.load(Relaxed) < FORCED_UNTIL.load(Relaxed) {
        return Err(NEXT_FORCED);
    }
    let state = match LANE.state.try_lock() {
        Ok(state) => state,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return Err(NEXT_BUSY),
    };
    let Some(first) = state.items.front() else {
        return Err(NEXT_EMPTY);
    };
    match &first.what {
        Job::Run(_, lists, order) => {
            Ok((first.number, order.iter().map(|&i| std::ptr::from_ref(lists[i].host())).collect()))
        }
        _ => Err(NEXT_NOT_A_RUN),
    }
}

/// Under `VICTORY_SUBMIT_STEPS_FAST=1`: like [`next_run`], but mirrors
/// [`Lane::step`]'s oldest-ready-head selection across queues by skipping
/// leading `Job::Signal`s and already-met / flight-met waits, and unfolding at
/// most one already-translated `Job::Lists` in place so `ask_ahead` can start
/// `GetWriteWatch` on `victory-ask` while the current submission finishes its
/// card copies (~1.6 ms) and `card_steps` (~1.5 ms). Never blocks on `LANE`
/// (`try_lock`), never holds `LANE` while checking fences/memory/flights, and
/// never peeks past a ready `Job::Present` or an unmet wait on the same queue.
pub(crate) fn next_run_peek(
    current_runs: &[&crate::host::HostList],
) -> Result<(u64, Vec<*const crate::host::HostList>), usize> {
    if !OURS.get() {
        return Err(NEXT_NOT_OURS);
    }
    if PRESENTS_GONE.load(Relaxed) < FORCED_UNTIL.load(Relaxed) {
        return Err(NEXT_FORCED);
    }
    enum Probe {
        Found(u64, Vec<*const crate::host::HostList>),
        Fence(usize, usize, u64),
        Value(usize, crate::list::ValueWait),
        Unfolded,
        Done(usize),
    }
    let mut blocked_queues: Vec<usize> = Vec::new();
    let mut unfolded_one = false;
    let mut idx = 0usize;
    loop {
        let probe = {
            let mut state = match LANE.state.try_lock() {
                Ok(state) => state,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return Err(NEXT_BUSY),
            };
            if state.items.is_empty() {
                Probe::Done(NEXT_EMPTY)
            } else {
                loop {
                    if idx >= state.items.len() {
                        break Probe::Done(NEXT_NOT_A_RUN);
                    }
                    let queue = state.items[idx].queue;
                    if blocked_queues.contains(&queue) {
                        idx += 1;
                        continue;
                    }
                    match &state.items[idx].what {
                        Job::Signal(..) => {
                            idx += 1;
                        }
                        &Job::Wait(fence, value) => {
                            break Probe::Fence(queue, fence, value);
                        }
                        Job::Value(_, wait) => {
                            break Probe::Value(queue, *wait);
                        }
                        Job::Lists(_, recordings) => {
                            if !unfolded_one && recordings.iter().all(|r| r.done()) {
                                unfolded_one = true;
                                let entry = state.items.remove(idx).unwrap();
                                Lane::unfold(&mut state, idx, entry);
                                break Probe::Unfolded;
                            }
                            blocked_queues.push(queue);
                            idx += 1;
                        }
                        Job::Run(_, lists, order) => {
                            let number = state.items[idx].number;
                            let hosts = order.iter().map(|&i| std::ptr::from_ref(lists[i].host())).collect();
                            break Probe::Found(number, hosts);
                        }
                        Job::Present(..) => {
                            if blocked_queues.is_empty() {
                                break Probe::Done(NEXT_NOT_A_RUN);
                            }
                            blocked_queues.push(queue);
                            idx += 1;
                        }
                        Job::Joined(..) => {
                            blocked_queues.push(queue);
                            idx += 1;
                        }
                    }
                }
            }
        };
        match probe {
            Probe::Found(number, hosts) => return Ok((number, hosts)),
            Probe::Done(why) => return Err(why),
            Probe::Unfolded => {
                LANE.moved.notify_all();
                // Re-inspect `idx`, which now holds the first unfolded entry.
            }
            Probe::Fence(queue, fence, value) => {
                if crate::fence::completed(fence as This) < value {
                    blocked_queues.push(queue);
                }
                idx += 1;
            }
            Probe::Value(queue, wait) => {
                let met = wait.met()
                    || (crate::host::late() && crate::host::late_met_known(&wait) == Some(true))
                    || current_runs.iter().any(|l| crate::host::will_meet(l, &wait));
                if !met {
                    blocked_queues.push(queue);
                }
                idx += 1;
            }
        }
    }
}

/// Contiguous prefix of ready `Job::Run` entries at the front of `LANE`
/// (before any wait, present, or non-run item), as `(entry_number, list_count)`.
/// Used under `VICTORY_WATCH_FAST=1` right BEFORE a submission's `GetWriteWatch`
/// asking begins: every entry in this prefix was already submitted by the title
/// with no wait ahead of it, so its CPU writes are already visible to that asking.
/// Never blocks on `LANE.state` (`try_lock`).
pub(crate) fn ready_runs_prefix() -> Vec<(u64, usize)> {
    if !OURS.get() {
        return Vec::new();
    }
    if PRESENTS_GONE.load(Relaxed) < FORCED_UNTIL.load(Relaxed) {
        return Vec::new();
    }
    let state = match LANE.state.try_lock() {
        Ok(state) => state,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return Vec::new(),
    };
    let mut out = Vec::new();
    for entry in &state.items {
        match &entry.what {
            Job::Run(_, _, order) => out.push((entry.number, order.len())),
            _ => break,
        }
    }
    out
}

/// Result of [`next_run_fast`]: the next wait-free submission's entry number,
/// its read-only host-list pointers, and an optional [`Recordings`] guard
/// keeping translated `Job::Lists` recordings alive while `hosts` are read.
pub(crate) struct NextRun {
    pub(crate) number: u64,
    pub(crate) hosts: Vec<*const crate::host::HostList>,
    pub(crate) from_lists: bool,
    _keep: Option<Recordings>,
}

/// Entry in the wait-free ready prefix snapshotted right before a write-watch
/// asking begins (`VICTORY_WATCH_ASK_FAST=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadyRun {
    pub(crate) number: u64,
    /// Known list count of the entry's first `Job::Run`, or `None` if the entry
    /// was still translating (`Job::Lists`) when snapshotted.
    pub(crate) lists: Option<usize>,
    /// True iff the entire entry is known to contain no internal `ValueWait`.
    pub(crate) wait_free: bool,
}

/// `VICTORY_WATCH_ASK_FAST=1` version of [`next_run`]: skips leading
/// transparent `Job::Signal` entries (no wait, no submission lock, no title
/// writes) and peeks both unfolded `Job::Run` and fully-translated `Job::Lists`
/// (up to the first `cut_list`, matching [`jobs_of`]). Stops at any wait,
/// present, `cut_list` at index 0, or still-translating `Job::Lists`.
pub(crate) fn next_run_fast() -> Result<NextRun, usize> {
    if !OURS.get() {
        return Err(NEXT_NOT_OURS);
    }
    if PRESENTS_GONE.load(Relaxed) < FORCED_UNTIL.load(Relaxed) {
        return Err(NEXT_FORCED);
    }
    enum Peek {
        Run(u64, Vec<*const crate::host::HostList>),
        Lists(u64, Recordings),
    }
    let peek = {
        let state = match LANE.state.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Err(NEXT_BUSY),
        };
        let mut found = None;
        for entry in &state.items {
            match &entry.what {
                Job::Signal(..) => continue,
                Job::Run(_, lists, order) => {
                    let hosts: Vec<*const crate::host::HostList> =
                        order.iter().map(|&i| std::ptr::from_ref(lists[i].host())).collect();
                    found = Some(Ok(Peek::Run(entry.number, hosts)));
                    break;
                }
                Job::Lists(_, recordings) => {
                    if recordings.iter().all(|r| r.done()) {
                        found = Some(Ok(Peek::Lists(entry.number, recordings.clone())));
                    } else {
                        found = Some(Err(NEXT_NOT_A_RUN));
                    }
                    break;
                }
                _ => {
                    found = Some(Err(NEXT_NOT_A_RUN));
                    break;
                }
            }
        }
        match found {
            Some(Ok(p)) => p,
            Some(Err(why)) => return Err(why),
            None => return Err(NEXT_EMPTY),
        }
    };
    match peek {
        Peek::Run(number, hosts) => {
            if hosts.is_empty() {
                return Err(NEXT_NOT_A_RUN);
            }
            Ok(NextRun { number, hosts, from_lists: false, _keep: None })
        }
        Peek::Lists(number, recordings) => {
            let mut hosts = Vec::with_capacity(recordings.len());
            for r in recordings.iter() {
                let back = r.back();
                if back.is_null() {
                    continue;
                }
                if crate::list::cut_list(back) {
                    if hosts.is_empty() {
                        return Err(NEXT_NOT_A_RUN);
                    }
                    break;
                }
                if let Some(h) = crate::list::host_list_peek(back) {
                    hosts.push(std::ptr::from_ref(h));
                }
            }
            if hosts.is_empty() {
                return Err(NEXT_NOT_A_RUN);
            }
            Ok(NextRun { number, hosts, from_lists: true, _keep: Some(recordings) })
        }
    }
}

/// `VICTORY_WATCH_ASK_FAST=1` version of [`ready_runs_prefix`]: collects all
/// contiguous wait-free `Job::Run` and `Job::Lists` entries at the front of
/// `LANE` (skipping transparent `Job::Signal`s), stopping at any `Job::Wait`,
/// `Job::Value`, `Job::Present`, `cut_list`, or incomplete `Job::Lists` (whose
/// first pre-wait part is still eligible because it was already submitted
/// before the asking started).
pub(crate) fn ready_runs_prefix_fast() -> Vec<ReadyRun> {
    if !OURS.get() {
        return Vec::new();
    }
    if PRESENTS_GONE.load(Relaxed) < FORCED_UNTIL.load(Relaxed) {
        return Vec::new();
    }
    enum Candidate {
        Run(u64, usize),
        DoneLists(u64, Recordings),
    }
    let candidates = {
        let state = match LANE.state.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Vec::new(),
        };
        let mut list = Vec::new();
        for entry in &state.items {
            if list.len() >= 32 {
                break;
            }
            match &entry.what {
                Job::Signal(..) => continue,
                Job::Run(_, _, order) => list.push(Candidate::Run(entry.number, order.len())),
                Job::Lists(_, recordings) => {
                    if recordings.iter().all(|r| r.done()) {
                        list.push(Candidate::DoneLists(entry.number, recordings.clone()));
                    } else {
                        // Do not carry an untranslated `Job::Lists`: it may start with a
                        // `cut_list` (`Job::Value`) whose unfolded `Job::Run` shares `entry.number`.
                        break;
                    }
                }
                _ => break,
            }
        }
        list
    };
    let mut out = Vec::with_capacity(candidates.len());
    for cand in candidates {
        match cand {
            Candidate::Run(number, len) => {
                out.push(ReadyRun { number, lists: Some(len), wait_free: true });
            }
            Candidate::DoneLists(number, recordings) => {
                let mut first = 0usize;
                let mut has_cut = false;
                for r in recordings.iter() {
                    let back = r.back();
                    if back.is_null() {
                        continue;
                    }
                    if crate::list::cut_list(back) {
                        has_cut = true;
                        break;
                    }
                    if crate::list::host_list_peek(back).is_some() {
                        first += 1;
                    }
                }
                if first == 0 {
                    break;
                }
                out.push(ReadyRun { number, lists: Some(first), wait_free: !has_cut });
                if has_cut {
                    break;
                }
            }
        }
    }
    out
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Per queue: its submissions in the line (or being done) that the host has
/// not taken in yet; [`QUEUED`] without the presents, raised and lowered at
/// the same places: raised before a submission goes into the line, lowered
/// only after the host has put it among the flights in the air. Kept in every
/// mode (a page remap asks it, `crate::host::remap_wait`).
static PER_QUEUE: QueueCounts<16> = QueueCounts::new();

/// A count for each of up to `N` queues (by address; a slot is never given
/// back: the title makes a handful of queues), and one shared by the queues
/// that found no slot, which counts for every queue.
pub(super) struct QueueCounts<const N: usize> {
    queues: [std::sync::atomic::AtomicUsize; N],
    counts: [AtomicU64; N],
    spill: AtomicU64,
}

impl<const N: usize> QueueCounts<N> {
    pub(super) const fn new() -> Self {
        QueueCounts {
            queues: [const { std::sync::atomic::AtomicUsize::new(0) }; N],
            counts: [const { AtomicU64::new(0) }; N],
            spill: AtomicU64::new(0),
        }
    }

    /// `queue`'s slot; given it if it has none and one is free (`claim`).
    fn slot(&self, queue: usize, claim: bool) -> Option<usize> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        for (i, slot) in self.queues.iter().enumerate() {
            match slot.load(Acquire) {
                q if q == queue => return Some(i),
                0 if claim => match slot.compare_exchange(0, queue, AcqRel, Acquire) {
                    Ok(_) => return Some(i),
                    Err(q) if q == queue => return Some(i),
                    Err(_) => {}
                },
                0 => return None,
                _ => {}
            }
        }
        None
    }

    fn count(&self, queue: usize) -> &AtomicU64 {
        self.slot(queue, true).map_or(&self.spill, |i| &self.counts[i])
    }

    pub(super) fn add(&self, queue: usize, n: u64) {
        if n > 0 {
            self.count(queue).fetch_add(n, std::sync::atomic::Ordering::AcqRel);
        }
    }

    pub(super) fn sub(&self, queue: usize, n: u64) {
        if n > 0 {
            self.count(queue).fetch_sub(n, std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// `queue`'s submissions not taken in by the host (with those of the
    /// queues that found no slot).
    pub(super) fn of(&self, queue: usize) -> u64 {
        use std::sync::atomic::Ordering::Acquire;
        let own = self.slot(queue, false).map_or(0, |i| self.counts[i].load(Acquire));
        own + self.spill.load(Acquire)
    }
}

/// A `Lists` entry of `queue` became `runs` submissions.
fn unfolded<const N: usize>(counts: &QueueCounts<N>, queue: usize, runs: u64) {
    // Up first, so that the count is never 0 in between.
    counts.add(queue, runs);
    counts.sub(queue, 1);
}

/// A submission of `queue`, with `parts` more taken along with it, is among
/// the flights in the air.
fn ran<const N: usize>(counts: &QueueCounts<N>, queue: usize, parts: usize) {
    counts.sub(queue, 1 + parts as u64);
}

/// For a page remap on `queue` (`crate::host::remap_wait`): whether the queue
/// has submissions the host has not taken in yet; whether it has a wait for
/// a fence in the line (met or not: it may order it behind another queue's
/// work still in the line); whether anything is in the line at all.
pub(super) fn holds(queue: usize) -> (bool, bool, bool) {
    let own = PER_QUEUE.of(queue) > 0;
    let waits = LANE.queue_waits(queue);
    (own, waits, QUEUED.load(std::sync::atomic::Ordering::Acquire) > 0)
}

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present; parts joined; what our thread spent taking the
/// lists of submissions whose translation was done out of the line.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Microseconds of [`Lane::unfold`] (the lists detached, new host lists
/// given to the title's lists), under the line's lock and not in [`BUSY`].
const UNFOLDING: usize = 11;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

/// Just-in-time title pacing (`VICTORY_JIT_SIM=1`, off by default):
/// shifts excess `wait_presents(1)` slack to BEFORE the title simulates and
/// samples input for the next frame, keeping a 4 ms safety cushion so
/// `victory-submit` is never starved.
fn jit_sim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JIT_SIM").is_some_and(|v| v == "1"))
}

const JIT_WINDOW: usize = 8;
const JIT_MARGIN_US: u64 = 4_000;
const JIT_MAX_SLEEP_US: u64 = 12_000;
const JIT_BAIL_WAITED_US: u64 = 1_000;

struct JitPacer {
    slack: [u64; JIT_WINDOW],
    cursor: usize,
    filled: usize,
    prev_sleep_us: u64,
}

impl JitPacer {
    const fn new() -> Self {
        Self {
            slack: [0; JIT_WINDOW],
            cursor: 0,
            filled: 0,
            prev_sleep_us: 0,
        }
    }

    /// Records how long `wait_presents` blocked on the frame just queued, and
    /// returns how many microseconds to sleep BEFORE returning to the title
    /// (shifting idle slack ahead of next-frame input sampling).
    fn next_sleep_us(&mut self, waited_us: u64) -> u64 {
        let total_slack = self.prev_sleep_us.saturating_add(waited_us);
        self.slack[self.cursor] = total_slack;
        self.cursor = (self.cursor + 1) % JIT_WINDOW;
        if self.filled < JIT_WINDOW {
            self.filled += 1;
        }
        if waited_us < JIT_BAIL_WAITED_US {
            // CPU-bound frame or hitch touched the floor: bail immediately to 0.
            self.slack = [0; JIT_WINDOW];
            self.filled = 0;
            self.prev_sleep_us = 0;
            return 0;
        }
        let min_slack = self.slack[..self.filled].iter().copied().min().unwrap_or(0);
        let sleep = min_slack.saturating_sub(JIT_MARGIN_US).min(JIT_MAX_SLEEP_US);
        self.prev_sleep_us = sleep;
        sleep
    }
}

static JIT_PACER: Mutex<JitPacer> = Mutex::new(JitPacer::new());

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let wanted = match std::env::var_os("VICTORY_ASYNC_SUBMIT") {
            Some(v) => v == "1",
            None => crate::list::thin::wanted(),
        };
        wanted && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_submit_core("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(std::sync::atomic::Ordering::Acquire)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// A thin-list recording at `recording` finished translating
/// (`VICTORY_PRESENT_OVERLAP=1` targeted wake).
pub(super) fn wake_for_recording(recording: usize) {
    LANE.wake_for_recording(recording);
}

/// RAII ticket held by an overlapped `Published::Show` on `victory-send`
/// (`VICTORY_PRESENT_OVERLAP=1`). Keeps `LANE.state.in_flight_shows` elevated
/// until `Present` and `present_ends` complete so title-thread `wait_presents`
/// preserves exact baseline input-frame backpressure with zero extra input lag.
pub(crate) struct ShowTicket {
    active: bool,
}

impl ShowTicket {
    /// No-op ticket (for inline fallback / tests).
    #[allow(dead_code)]
    pub(crate) fn none() -> Self {
        ShowTicket { active: false }
    }
}

impl Drop for ShowTicket {
    fn drop(&mut self) {
        if self.active {
            LANE.show_done();
        }
    }
}

/// Acquires a [`ShowTicket`] before publishing an overlapped `Show` onto
/// `victory-send`.
pub(crate) fn show_queued() -> ShowTicket {
    LANE.show_queued();
    ShowTicket { active: true }
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        PER_QUEUE.add(queue, 1);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, recordings)]);
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, std::sync::atomic::Ordering::AcqRel);
    PER_QUEUE.add(queue, runs);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(|wait| Job::Value(queue, wait)));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    crate::frame_trace::mark("prior.wait", shown.frame, 0);
    LANE.wait_presents(frames_most());
    crate::frame_trace::mark("prior.resume", shown.frame, 0);
    let waited_us = began.elapsed().as_micros() as u64;
    STATS[AT_PRESENT].fetch_add(waited_us, Relaxed);
    if jit_sim() && frames_most() >= 1 {
        let sleep_us = JIT_PACER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_sleep_us(waited_us);
        if sleep_us > 0 {
            std::thread::sleep(Duration::from_micros(sleep_us));
        }
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms, and {:.2} ms more taking translated lists out of the \
         line (under its lock); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(UNFOLDING),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn waits(&self) -> bool {
            matches!(self, T::Wait(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// (Ported from Belobug/VIctory-Belobug-AMD 673be0e.) A submission is
    /// done with the mark taken when it was put in the line, or, behind a
    /// wait of its queue, at least the one taken when that wait went (what
    /// is behind a wait may be written only before it is met); one taken
    /// along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod remap_tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of these tests: a submission, a present, a wait.
    enum J {
        Run(Log),
        Present,
        Wait(usize, u64),
    }

    impl Work for J {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &J::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(_: &(usize, u64)) -> bool {
            false
        }
        fn shows(&self) -> bool {
            matches!(self, J::Present)
        }
        fn runs(&self) -> bool {
            matches!(self, J::Run(..))
        }
        fn waits(&self) -> bool {
            matches!(self, J::Wait(..))
        }
        fn go(self, _: bool) {
            if let J::Run(log) = self {
                log.lock().unwrap().push("ran".into());
            }
        }
    }

    const A: usize = 0x1000;
    const B: usize = 0x2000;

    /// What a remap on queue `A` is told: own submissions, own wait.
    fn told(counts: &QueueCounts<4>, lane: &Lane<J>) -> (bool, bool) {
        (counts.of(A) > 0, lane.queue_waits(A))
    }

    #[test]
    fn a_present_alone_in_the_line_holds_no_remap() {
        let (counts, lane) = (QueueCounts::<4>::new(), Lane::new());
        // A present is put in the line uncounted (`present`).
        lane.push(A, [J::Present]);
        assert_eq!(told(&counts, &lane), (false, false));
    }

    #[test]
    fn a_submission_of_its_own_queue_holds_the_remap() {
        let (counts, lane) = (QueueCounts::<4>::new(), Lane::new());
        let log: Log = Default::default();
        counts.add(A, 1);
        lane.push(A, [J::Run(log.clone())]);
        assert_eq!(told(&counts, &lane), (true, false));
        // Among the flights: no longer.
        ran(&counts, A, 0);
        assert!(!told(&counts, &lane).0);
    }

    #[test]
    fn another_queues_submission_alone_holds_no_remap() {
        let (counts, lane) = (QueueCounts::<4>::new(), Lane::new());
        let log: Log = Default::default();
        counts.add(B, 2);
        lane.push(B, [J::Run(log.clone()), J::Run(log)]);
        lane.push(B, [J::Wait(0x30, 1)]);
        assert_eq!(told(&counts, &lane), (false, false));
        assert_eq!(counts.of(B), 2);
    }

    #[test]
    fn a_wait_of_its_own_queue_holds_the_remap() {
        let (counts, lane) = (QueueCounts::<4>::new(), Lane::new());
        lane.push(A, [J::Wait(0x30, 1)]);
        assert_eq!(told(&counts, &lane), (false, true));
    }

    /// A `Lists` entry counted as one becomes its submissions: the count is
    /// never 0 on the way and ends at their number; each goes down as it is
    /// among the flights, a joined one by its parts too.
    #[test]
    fn the_count_follows_unfolding_and_joined_parts() {
        let counts = QueueCounts::<4>::new();
        counts.add(A, 1);
        unfolded(&counts, A, 4);
        assert_eq!(counts.of(A), 4);
        // A submission with two more taken along: 1 + 2.
        ran(&counts, A, 2);
        assert_eq!(counts.of(A), 1);
        ran(&counts, A, 0);
        assert_eq!(counts.of(A), 0);
        // An entry that became no submission.
        counts.add(A, 1);
        unfolded(&counts, A, 0);
        assert_eq!(counts.of(A), 0);
        assert_eq!(counts.of(B), 0);
    }

    /// Queues past the table share one count, which counts for every queue.
    #[test]
    fn queues_past_the_table_count_for_all() {
        let counts = QueueCounts::<2>::new();
        counts.add(A, 1);
        counts.add(B, 1);
        counts.add(0x3000, 1);
        assert_eq!(counts.of(A), 2);
        assert_eq!(counts.of(0x4000), 1);
        counts.sub(0x3000, 1);
        assert_eq!(counts.of(0x4000), 0);
        assert_eq!(counts.of(B), 1);
    }

    #[test]
    fn latency_jit_pacer_cuts_gpu_slack_and_bails_on_cpu_bound() {
        let mut pacer = JitPacer::new();
        // Steady GPU-bound gameplay: title waits 11 ms in wait_presents(1).
        // Frame 1: prev_sleep=0, waited=11ms -> total_slack=11ms -> sleep=11-4=7ms.
        let s1 = pacer.next_sleep_us(11_000);
        assert_eq!(s1, 7_000);
        // Frame 2: slept 7ms before sim, so wait_presents now waits only 4ms -> total_slack=11ms -> stays steady at 7ms (no oscillation!).
        let s2 = pacer.next_sleep_us(4_000);
        assert_eq!(s2, 7_000);
        // Frame 3: slightly tighter frame (waited 3ms -> total_slack=10ms) -> sleep trims to 6ms.
        let s3 = pacer.next_sleep_us(3_000);
        assert_eq!(s3, 6_000);
        // Frame 4: sudden BOAT shore sweep / CPU-bound spike (waited 500us < 1ms) -> instant bailout to 0!
        let s4 = pacer.next_sleep_us(500);
        assert_eq!(s4, 0);
        // Frame 5: still CPU-bound (waited 2ms < 4ms margin) -> stays 0.
        let s5 = pacer.next_sleep_us(2_000);
        assert_eq!(s5, 0);
        // Very high slack is capped at JIT_MAX_SLEEP_US (12 ms).
        let mut high = JitPacer::new();
        assert_eq!(high.next_sleep_us(25_000), JIT_MAX_SLEEP_US);
    }

    /// `VICTORY_WATCH_ASK_FAST=1`: verifies `Lane::step` records joined-part
    /// `(entry_number, list_count, passed_wait)` accurately across transparent
    /// signals (`passed_wait == false`) and met waits (`passed_wait == true`).
    #[test]
    fn watch_ask_fast_going_parts_tracks_wait_boundaries() {
        let _one = crate::watch::one_submission();
        crate::watch::set_test_watch_ask_fast(Some(true));

        #[derive(Clone)]
        enum Mock {
            Run(usize, Arc<Mutex<Vec<(u64, usize, bool)>>>),
            Signal,
            MetWait,
        }
        impl Work for Mock {
            type Ask = bool;
            fn ask(&self) -> Option<bool> {
                match self {
                    Mock::MetWait => Some(true),
                    _ => None,
                }
            }
            fn met(&a: &bool) -> bool {
                a
            }
            fn shows(&self) -> bool {
                false
            }
            fn runs(&self) -> bool {
                matches!(self, Mock::Run(..))
            }
            fn run_list_count(&self) -> Option<usize> {
                match self {
                    Mock::Run(n, _) => Some(*n),
                    _ => None,
                }
            }
            fn take_along(&mut self, next: Self) -> Result<bool, Self> {
                match (&mut *self, next) {
                    (Mock::Run(n, _), Mock::Run(m, _)) => {
                        *n += m;
                        Ok(true)
                    }
                    (Mock::Run(..), Mock::Signal | Mock::MetWait) => Ok(false),
                    (_, other) => Err(other),
                }
            }
            fn go(self, _: bool) {
                if let Mock::Run(_, out) = self {
                    OURS.set(true);
                    *out.lock().unwrap() = going_parts();
                    OURS.set(false);
                }
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        let lane: Lane<Mock> = Lane::new();
        // Entry 0: Run(2), Entry 1: Signal, Entry 2: Run(3), Entry 3: MetWait, Entry 4: Run(1)
        lane.push(
            A,
            [
                Mock::Run(2, captured.clone()),
                Mock::Signal,
                Mock::Run(3, captured.clone()),
                Mock::MetWait,
                Mock::Run(1, captured.clone()),
            ],
        );
        lane.look(u64::MAX);
        let got = captured.lock().unwrap().clone();
        crate::watch::set_test_watch_ask_fast(None);
        assert_eq!(
            got,
            vec![(2, 3, false), (4, 1, true)],
            "part after Signal must have passed_wait=false; part after MetWait must have passed_wait=true"
        );
    }
}

#[cfg(test)]
mod present_overlap_tests {
    use super::*;
    use std::sync::Arc;

    enum ShowJob {
        Present,
    }

    impl Work for ShowJob {
        type Ask = ();
        fn ask(&self) -> Option<()> {
            None
        }
        fn met(_: &()) -> bool {
            true
        }
        fn shows(&self) -> bool {
            matches!(self, ShowJob::Present)
        }
        fn runs(&self) -> bool {
            false
        }
        fn waits(&self) -> bool {
            false
        }
        fn go(self, _: bool) {}
    }

    #[test]
    fn present_overlap_show_ticket_zero_extra_input_lag_backpressure() {
        let lane = Lane::<ShowJob>::new();
        // Frame 1 dequeued from LANE and now in flight on `victory-send`.
        lane.show_queued();
        // Title queues Frame 2 into LANE (`presents = 1`, `in_flight_shows = 1` => 2 > 1).
        lane.push(1, [ShowJob::Present]);

        std::thread::scope(|scope| {
            let title = scope.spawn(|| lane.wait_presents(1));
            std::thread::sleep(Duration::from_millis(25));
            assert!(
                !title.is_finished(),
                "title must block while 1 present is queued and 1 is in flight on victory-send"
            );
            // Frame 1's Show finishes on `victory-send` (`ShowTicket::drop`).
            lane.show_done();
            title.join().unwrap();
        });

        // Also check `most = 0`: an in-flight Show alone blocks `wait_presents(0)`.
        lane.look_overlap(u64::MAX, true);
        lane.show_queued();
        std::thread::scope(|scope| {
            let title = scope.spawn(|| lane.wait_presents(0));
            std::thread::sleep(Duration::from_millis(25));
            assert!(!title.is_finished(), "wait_presents(0) must block while Show is in flight");
            lane.show_done();
            title.join().unwrap();
        });
    }

    enum RecJob {
        Folded(Arc<AtomicBool>, Arc<AtomicU64>),
        Run(Arc<AtomicU64>),
        Signal,
    }

    impl Work for RecJob {
        type Ask = Arc<AtomicBool>;
        fn ask(&self) -> Option<Self::Ask> {
            match self {
                RecJob::Folded(flag, _) => Some(flag.clone()),
                _ => None,
            }
        }
        fn met(flag: &Self::Ask) -> bool {
            flag.load(Acquire)
        }
        fn waiting_token(flag: &Self::Ask) -> Option<usize> {
            if flag.load(Acquire) {
                None
            } else {
                Some(Arc::as_ptr(flag) as usize)
            }
        }
        fn token_done(flag: &Self::Ask, token: usize) -> bool {
            Arc::as_ptr(flag) as usize != token || flag.load(SeqCst)
        }
        fn folded(&self) -> bool {
            matches!(self, RecJob::Folded(..))
        }
        fn unfold(self) -> Vec<Self> {
            match self {
                RecJob::Folded(_, done) => vec![RecJob::Run(done)],
                other => vec![other],
            }
        }
        fn shows(&self) -> bool {
            false
        }
        fn runs(&self) -> bool {
            matches!(self, RecJob::Run(..) | RecJob::Folded(..))
        }
        fn waits(&self) -> bool {
            false
        }
        fn go(self, _: bool) {
            if let RecJob::Run(done) = self {
                done.fetch_add(1, AcqRel);
            }
        }
    }

    #[test]
    fn present_overlap_targeted_recording_wake_and_lock_fusion_bench() {
        // 1) Dekker zero-lost-wakeup stress test with targeted recording wakes.
        let lane: &'static Lane<RecJob> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve_inner(true));

        let completed = Arc::new(AtomicU64::new(0));
        const ROUNDS: u64 = 200;
        for round in 0..ROUNDS {
            let target = Arc::new(AtomicBool::new(false));
            let target_id = Arc::as_ptr(&target) as usize;
            lane.push(1, [RecJob::Folded(target.clone(), completed.clone())]);

            std::thread::scope(|scope| {
                // 3 noise threads finishing unrelated recordings + 1 thread finishing target.
                for w in 0..3usize {
                    scope.spawn(move || {
                        for k in 0..8usize {
                            let unrelated = 0xDEAD_0000 + w * 1024 + k * 8;
                            lane.wake_for_recording_inner(unrelated, true);
                        }
                    });
                }
                let target_clone = target.clone();
                scope.spawn(move || {
                    if round % 3 == 0 {
                        std::thread::yield_now();
                    }
                    target_clone.store(true, SeqCst);
                    lane.wake_for_recording_inner(target_id, true);
                });
            });

            let deadline = Instant::now() + Duration::from_secs(2);
            while completed.load(Acquire) <= round {
                assert!(
                    Instant::now() < deadline,
                    "lost wakeup on round {round} (completed={})",
                    completed.load(Acquire)
                );
                std::thread::yield_now();
            }
        }
        assert_eq!(completed.load(Acquire), ROUNDS);

        // 2) Microbenchmark A: 200 unrelated recording completions/frame while
        //    worker is parked on a specific target recording.
        let bench_lane = Lane::<RecJob>::new();
        let waited_flag = Arc::new(AtomicBool::new(false));
        let waited_id = Arc::as_ptr(&waited_flag) as usize;
        bench_lane.push(1, [RecJob::Folded(waited_flag.clone(), Arc::new(AtomicU64::new(0)))]);
        bench_lane.waiting_recording.store(waited_id, SeqCst);
        bench_lane.sleeping.store(true, SeqCst);

        const WAKE_FRAMES: usize = 2_000;
        const UNRELATED_PER_FRAME: usize = 200;
        let t0 = Instant::now();
        for f in 0..WAKE_FRAMES {
            for k in 0..UNRELATED_PER_FRAME {
                bench_lane.wake_for_recording_inner(0xBEEF_0000 + ((f + k) & 0xFF) * 8, false);
            }
        }
        let base_wake_us = t0.elapsed().as_secs_f64() * 1e6 / WAKE_FRAMES as f64;

        let t1 = Instant::now();
        for f in 0..WAKE_FRAMES {
            for k in 0..UNRELATED_PER_FRAME {
                bench_lane.wake_for_recording_inner(0xBEEF_0000 + ((f + k) & 0xFF) * 8, true);
            }
        }
        let opt_wake_us = t1.elapsed().as_secs_f64() * 1e6 / WAKE_FRAMES as f64;
        eprintln!(
            "[bench] recording wake (200 unrelated/frame): baseline={base_wake_us:.2} us/f, overlap={opt_wake_us:.2} us/f ({:.2}x)",
            base_wake_us / opt_wake_us.max(1e-6)
        );

        // 3) Microbenchmark B: Lane::step_inner lock fusion + reusable heads Vec
        //    (40 entries/frame: 20 Run + 20 Signal).
        let step_lane = Lane::<RecJob>::new();
        let sink = Arc::new(AtomicU64::new(0));
        const STEP_FRAMES: usize = 3_000;
        let mut base_total = Duration::ZERO;
        let mut opt_total = Duration::ZERO;
        for _ in 0..STEP_FRAMES {
            for _ in 0..20 {
                step_lane.push(1, [RecJob::Run(sink.clone()), RecJob::Signal]);
            }
            let s = Instant::now();
            step_lane.look_overlap(u64::MAX, false);
            base_total += s.elapsed();

            for _ in 0..20 {
                step_lane.push(1, [RecJob::Run(sink.clone()), RecJob::Signal]);
            }
            let s = Instant::now();
            step_lane.look_overlap(u64::MAX, true);
            opt_total += s.elapsed();
        }
        assert_eq!(sink.load(Relaxed), (STEP_FRAMES * 40) as u64);
        let base_step_us = base_total.as_secs_f64() * 1e6 / STEP_FRAMES as f64;
        let opt_step_us = opt_total.as_secs_f64() * 1e6 / STEP_FRAMES as f64;
        eprintln!(
            "[bench] Lane::step (40 items/frame): baseline={base_step_us:.2} us/f, overlap={opt_step_us:.2} us/f ({:.2}x)",
            base_step_us / opt_step_us.max(1e-6)
        );
    }
}
