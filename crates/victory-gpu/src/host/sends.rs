//! The hand-over between the thread that prepares submissions and the thread
//! that sends them (`VICTORY_SUBMIT_SPLIT`, `super::split_send`): what is
//! published stands here, in the order it was published, until the sender
//! has sent it.
//!
//! One thread publishes at a time (whoever holds the submission lock) and
//! one thread takes ([`Taker`]). Whoever must go to the queue behind
//! everything published waits here first ([`Sends::wait_sent`]), and whoever
//! publishes waits for room ([`Sends::wait_room`]). Neither waits for ever
//! for a sender that has ended, or that sends nothing while nothing it may
//! rightly wait for moves ([`Stuck`]): a wait with no end was what froze the
//! title on 2026-11-30 (`super::fence_stall_s`).
//!
//! Nothing here knows what a submission is: the order and the waits are
//! tested without a card.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Bounded pause-spin ceiling in [`Sends::wait_sent_fast`] / [`Sends::wait_room_fast`]
/// before sleeping on the OS condition variable (`VICTORY_SENDER_FAST=1`).
const FAST_WAIT_SPIN: Duration = Duration::from_micros(25);

struct State<T> {
    /// Published and not taken yet, oldest first.
    waiting: VecDeque<T>,
    /// How many were published, and how many of them were sent.
    published: u64,
    sent: u64,
    /// Published present items and how many of them have completed
    /// (`VICTORY_PRESENT_OVERLAP=1`).
    shows_published: u64,
    shows_done: u64,
    /// The taking end is gone: nothing more will be sent.
    ended: bool,
    /// `VICTORY_SENDER_FAST=1`: whether the taker is blocked waiting for work.
    taker_sleeping: bool,
    /// `VICTORY_SENDER_FAST=1`: how many callers are blocked waiting for `sent`.
    waiters: u32,
}

/// See the module's text.
pub(super) struct Sends<T> {
    state: Mutex<State<T>>,
    /// Something was published, taken or sent, or the taking end ended.
    moved: Condvar,
    /// `VICTORY_SENDER_FAST=1`: dedicated condition variable waking the taker alone.
    taker_wake: Condvar,
    /// `VICTORY_SENDER_FAST=1`: dedicated condition variable waking `wait_sent` / `wait_room`.
    waiter_wake: Condvar,
    /// Whether anything was ever published. Until then nobody has anything
    /// to wait for and no wait takes the lock, so a run that never publishes
    /// is as one without this.
    ever: AtomicBool,
    /// `VICTORY_SENDER_FAST=1`: lock-free mirrors of `State::{published, taken, sent, ended}`.
    published_atomic: AtomicU64,
    taken_atomic: AtomicU64,
    sent_atomic: AtomicU64,
    ended_atomic: AtomicBool,
}

/// Why a wait for the sender gave up, with what was published and not sent
/// then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stuck {
    /// The thread that takes has ended.
    Ended { unsent: u64 },
    /// For so many slices of the wait in a row nothing was sent and nothing
    /// the sender may wait for moved.
    Stalled { unsent: u64, slices: u64 },
}

/// How a wait for the sender is kept from lasting for ever.
#[derive(Clone, Copy, Debug)]
pub(super) struct Patience {
    /// One slice of the wait. Slices are counted, not time read off a clock:
    /// a PC that sleeps through a wait has not seen a stall.
    pub(super) slice: Duration,
    /// The slices in a row without anything sent, and without the sender's
    /// own waits moving, after which the wait gives up (0: never).
    pub(super) limit: u64,
}

impl<T> Sends<T> {
    pub(super) const fn new() -> Self {
        Sends {
            state: Mutex::new(State {
                waiting: VecDeque::new(),
                published: 0,
                sent: 0,
                shows_published: 0,
                shows_done: 0,
                ended: false,
                taker_sleeping: false,
                waiters: 0,
            }),
            moved: Condvar::new(),
            taker_wake: Condvar::new(),
            waiter_wake: Condvar::new(),
            ever: AtomicBool::new(false),
            published_atomic: AtomicU64::new(0),
            taken_atomic: AtomicU64::new(0),
            sent_atomic: AtomicU64::new(0),
            ended_atomic: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether nothing was ever published (no lock is taken to say so).
    ///
    /// The flag is set by a publisher under the lock every waiter holds too
    /// (the submission lock), so a waiter that must wait never misses it.
    pub(super) fn never(&self) -> bool {
        !self.ever.load(Ordering::Relaxed)
    }

    /// How many are published and not sent now.
    pub(super) fn unsent(&self) -> u64 {
        if self.never() {
            return 0;
        }
        let state = self.lock();
        state.published - state.sent
    }

    /// `item` is published: it is taken behind everything published before
    /// it. How many are published and not sent with it; refused if the
    /// taking end has ended, when nothing would send it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn publish(&self, item: T) -> Result<u64, Stuck> {
        self.publish_kind_with(item, false, |_| {})
    }

    /// Like [`Sends::publish`], invoking `on_head` under the queue lock with
    /// the newly published item when it becomes the sole unsent (head) item.
    pub(super) fn publish_with(&self, item: T, on_head: impl FnOnce(&T)) -> Result<u64, Stuck> {
        self.publish_kind_with(item, false, on_head)
    }

    /// As [`Sends::publish`], for a present item (`VICTORY_PRESENT_OVERLAP=1`),
    /// tracked separately by [`Sends::wait_shows`] so the next frame's present
    /// waits only for the previous `Show` to complete and not for subsequent
    /// `Run` submissions queued behind it.
    pub(super) fn publish_show(&self, item: T) -> Result<u64, Stuck> {
        self.publish_kind_with(item, true, |_| {})
    }

    fn publish_kind_with(&self, item: T, show: bool, on_head: impl FnOnce(&T)) -> Result<u64, Stuck> {
        self.ever.store(true, Ordering::Relaxed);
        let mut state = self.lock();
        if state.ended {
            return Err(Stuck::Ended {
                unsent: state.published - state.sent,
            });
        }
        state.waiting.push_back(item);
        state.published += 1;
        if show {
            state.shows_published += 1;
        }
        let unsent = state.published - state.sent;
        if unsent == 1
            && let Some(head) = state.waiting.front()
        {
            on_head(head);
        }
        self.published_atomic.store(state.published, Ordering::Release);
        let wake_taker = state.taker_sleeping;
        drop(state);
        self.moved.notify_all();
        if wake_taker {
            self.taker_wake.notify_one();
        }
        Ok(unsent)
    }

    /// The taking end, for the one thread that sends.
    pub(super) fn taker(&self) -> Taker<'_, T> {
        Taker(self)
    }

    /// Waits until every published present item has finished (`shows_done ==
    /// shows_published`), without waiting for later non-show submissions queued
    /// behind it.
    pub(super) fn wait_shows(
        &self,
        patience: Patience,
        moving: impl FnMut() -> u64,
        said: impl FnMut(u64, u64),
    ) -> Result<Duration, Stuck> {
        if self.never() {
            return Ok(Duration::ZERO);
        }
        self.wait(|state| state.shows_done == state.shows_published, patience, moving, said)
    }

    /// Waits until everything published so far was sent; how long that took.
    /// The caller holds what a publisher holds, so nothing is published
    /// meanwhile.
    ///
    /// `moving`: a number that changes while the sender may rightly be
    /// waiting (the card working off what it was given); `said`: called at
    /// the end of each slice in which nothing moved, with the slices so far
    /// and what is not sent.
    pub(super) fn wait_sent(&self, patience: Patience, moving: impl FnMut() -> u64, said: impl FnMut(u64, u64)) -> Result<Duration, Stuck> {
        if self.never() {
            return Ok(Duration::ZERO);
        }
        self.wait(|state| state.sent == state.published, patience, moving, said)
    }

    /// Waits until fewer than `most` are published and not sent (one may
    /// always be); how long that took. `moving` and `said` as for
    /// [`Sends::wait_sent`].
    pub(super) fn wait_room(
        &self,
        most: u64,
        patience: Patience,
        moving: impl FnMut() -> u64,
        said: impl FnMut(u64, u64),
    ) -> Result<Duration, Stuck> {
        if self.never() {
            return Ok(Duration::ZERO);
        }
        let most = most.max(1);
        self.wait(|state| state.published - state.sent < most, patience, moving, said)
    }

    fn wait(
        &self,
        done: impl Fn(&State<T>) -> bool,
        patience: Patience,
        mut moving: impl FnMut() -> u64,
        mut said: impl FnMut(u64, u64),
    ) -> Result<Duration, Stuck> {
        let mut state = self.lock();
        if done(&state) {
            return Ok(Duration::ZERO);
        }
        let began = Instant::now();
        let (mut sent, mut moved, mut idle) = (state.sent, moving(), 0u64);
        loop {
            // (Done first: a sender that ended after it sent everything has
            // left nothing to wait for.)
            if done(&state) {
                return Ok(began.elapsed());
            }
            let unsent = state.published - state.sent;
            if state.ended {
                return Err(Stuck::Ended { unsent });
            }
            let (back, out) = self.moved.wait_timeout(state, patience.slice).unwrap_or_else(|e| e.into_inner());
            state = back;
            let now = moving();
            if state.sent != sent || now != moved {
                (sent, moved, idle) = (state.sent, now, 0);
            } else if out.timed_out() && !done(&state) && !state.ended {
                idle += 1;
                let unsent = state.published - state.sent;
                if patience.limit > 0 && idle >= patience.limit {
                    return Err(Stuck::Stalled { unsent, slices: idle });
                }
                said(idle, unsent);
            }
        }
    }

    /// Lock-free `unsent` check under `VICTORY_SENDER_FAST=1`.
    pub(super) fn unsent_fast(&self) -> u64 {
        if self.never() {
            return 0;
        }
        let published = self.published_atomic.load(Ordering::Acquire);
        let sent = self.sent_atomic.load(Ordering::Acquire);
        published.saturating_sub(sent)
    }

    /// `VICTORY_SENDER_FAST=1`: publishes `item` and wakes `taker_wake` ONLY
    /// when the taker is actually sleeping, avoiding redundant OS wakeups
    /// during bursts.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn publish_fast(&self, item: T) -> Result<u64, Stuck> {
        self.publish_fast_with(item, |_| {})
    }

    /// Like [`Sends::publish_fast`], invoking `on_head` under the queue lock
    /// when `item` becomes the sole unsent (head) item.
    pub(super) fn publish_fast_with(&self, item: T, on_head: impl FnOnce(&T)) -> Result<u64, Stuck> {
        self.ever.store(true, Ordering::Relaxed);
        let mut state = self.lock();
        if state.ended {
            return Err(Stuck::Ended {
                unsent: state.published - state.sent,
            });
        }
        state.waiting.push_back(item);
        state.published += 1;
        let unsent = state.published - state.sent;
        if unsent == 1
            && let Some(head) = state.waiting.front()
        {
            on_head(head);
        }
        self.published_atomic.store(state.published, Ordering::Release);
        let wake_taker = state.taker_sleeping;
        drop(state);
        if wake_taker {
            self.taker_wake.notify_one();
        }
        Ok(unsent)
    }

    /// `VICTORY_SENDER_FAST=1`: lock-free fast check + bounded pause-spin
    /// before sleeping on `waiter_wake`, preserving exact [`Patience`] and
    /// [`Stuck`] semantics.
    pub(super) fn wait_sent_fast(
        &self,
        patience: Patience,
        moving: impl FnMut() -> u64,
        said: impl FnMut(u64, u64),
    ) -> Result<Duration, Stuck> {
        if self.never() {
            return Ok(Duration::ZERO);
        }
        let target = self.published_atomic.load(Ordering::Acquire);
        if self.sent_atomic.load(Ordering::Acquire) >= target {
            return Ok(Duration::ZERO);
        }
        let began = Instant::now();
        let spin_cap = FAST_WAIT_SPIN.min(patience.slice);
        let mut step = 0u32;
        while !self.ended_atomic.load(Ordering::Acquire) {
            let cur_pub = self.published_atomic.load(Ordering::Acquire);
            if self.sent_atomic.load(Ordering::Acquire) >= cur_pub {
                return Ok(began.elapsed());
            }
            if step & 15 == 15 && began.elapsed() >= spin_cap {
                break;
            }
            step = step.wrapping_add(1);
            std::hint::spin_loop();
        }
        self.wait_fast(|state| state.sent == state.published, patience, moving, said, began)
    }

    /// `VICTORY_SENDER_FAST=1`: lock-free room check + bounded pause-spin
    /// before sleeping on `waiter_wake`, preserving exact [`Patience`] and
    /// [`Stuck`] semantics.
    pub(super) fn wait_room_fast(
        &self,
        most: u64,
        patience: Patience,
        moving: impl FnMut() -> u64,
        said: impl FnMut(u64, u64),
    ) -> Result<Duration, Stuck> {
        if self.never() {
            return Ok(Duration::ZERO);
        }
        let most = most.max(1);
        if self.unsent_fast() < most {
            return Ok(Duration::ZERO);
        }
        let began = Instant::now();
        let spin_cap = FAST_WAIT_SPIN.min(patience.slice);
        let mut step = 0u32;
        while !self.ended_atomic.load(Ordering::Acquire) {
            if self.unsent_fast() < most {
                return Ok(began.elapsed());
            }
            if step & 15 == 15 && began.elapsed() >= spin_cap {
                break;
            }
            step = step.wrapping_add(1);
            std::hint::spin_loop();
        }
        self.wait_fast(|state| state.published - state.sent < most, patience, moving, said, began)
    }

    fn wait_fast(
        &self,
        done: impl Fn(&State<T>) -> bool,
        patience: Patience,
        mut moving: impl FnMut() -> u64,
        mut said: impl FnMut(u64, u64),
        began: Instant,
    ) -> Result<Duration, Stuck> {
        let mut state = self.lock();
        if done(&state) {
            return Ok(began.elapsed());
        }
        let (mut sent, mut moved, mut idle) = (state.sent, moving(), 0u64);
        state.waiters += 1;
        let result = loop {
            if done(&state) {
                break Ok(began.elapsed());
            }
            let unsent = state.published - state.sent;
            if state.ended {
                break Err(Stuck::Ended { unsent });
            }
            let (back, out) = self.waiter_wake.wait_timeout(state, patience.slice).unwrap_or_else(|e| e.into_inner());
            state = back;
            let now = moving();
            if state.sent != sent || now != moved {
                (sent, moved, idle) = (state.sent, now, 0);
            } else if out.timed_out() && !done(&state) && !state.ended {
                idle += 1;
                let unsent = state.published - state.sent;
                if patience.limit > 0 && idle >= patience.limit {
                    break Err(Stuck::Stalled { unsent, slices: idle });
                }
                said(idle, unsent);
            }
        };
        state.waiters -= 1;
        result
    }
}

/// The taking end of a [`Sends`]. When it is dropped, as its thread ends in
/// whatever way, whoever waits for the sender is told ([`Stuck::Ended`]) and
/// nothing more is published.
pub(super) struct Taker<'a, T>(&'a Sends<T>);

impl<T> Taker<'_, T> {
    /// The oldest one published and not taken, once there is one.
    pub(super) fn take(&self) -> T {
        let mut state = self.0.lock();
        loop {
            if let Some(item) = state.waiting.pop_front() {
                return item;
            }
            state = self.0.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The one taken last was sent.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn sent(&self) {
        self.sent_with(|_| {});
    }

    /// The one taken last was sent; invokes `on_next` under the queue lock
    /// with the next oldest waiting item (or `None` if the queue is empty).
    pub(super) fn sent_with(&self, on_next: impl FnOnce(Option<&T>)) {
        let mut state = self.0.lock();
        state.sent += 1;
        self.0.sent_atomic.store(state.sent, Ordering::Release);
        on_next(state.waiting.front());
        let wake_waiters = state.waiters > 0;
        drop(state);
        self.0.moved.notify_all();
        if wake_waiters {
            self.0.waiter_wake.notify_all();
        }
    }

    /// `VICTORY_SENDER_FAST=1`: takes the oldest published item and returns
    /// `(item, woke_from_idle)`. Only marks `taker_sleeping` when the queue
    /// is empty and blocks on the dedicated `taker_wake` condvar.
    pub(super) fn take_fast(&self) -> (T, bool) {
        let mut state = self.0.lock();
        if let Some(item) = state.waiting.pop_front() {
            self.0.taken_atomic.fetch_add(1, Ordering::Release);
            return (item, false);
        }
        state.taker_sleeping = true;
        loop {
            state = self.0.taker_wake.wait(state).unwrap_or_else(|e| e.into_inner());
            if let Some(item) = state.waiting.pop_front() {
                state.taker_sleeping = false;
                self.0.taken_atomic.fetch_add(1, Ordering::Release);
                return (item, true);
            }
        }
    }

    /// `VICTORY_SENDER_FAST=1`: lock-free check whether another published item
    /// is already waiting in the FIFO behind the one just processed.
    pub(super) fn has_pending_fast(&self) -> bool {
        self.0.published_atomic.load(Ordering::Acquire) > self.0.taken_atomic.load(Ordering::Acquire)
    }

    /// `VICTORY_SENDER_FAST=1`: marks the last taken item sent, updates
    /// `sent_atomic`, and wakes `waiter_wake` ONLY when at least one waiter
    /// is actually blocked.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn sent_fast(&self) {
        self.sent_fast_with(|_| {});
    }

    /// Like [`Taker::sent_fast`], invoking `on_next` under the queue lock with
    /// the next oldest waiting item (or `None` if the queue is empty).
    pub(super) fn sent_fast_with(&self, on_next: impl FnOnce(Option<&T>)) {
        let mut state = self.0.lock();
        state.sent += 1;
        self.0.sent_atomic.store(state.sent, Ordering::Release);
        on_next(state.waiting.front());
        let wake_waiters = state.waiters > 0;
        drop(state);
        if wake_waiters {
            self.0.waiter_wake.notify_all();
        }
    }

    /// The present item taken last has finished (`Present`, post-present
    /// Streamline markers/state, and `Presenter::shown`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn show_done(&self) {
        self.show_done_with(|_| {});
    }

    /// Like [`Taker::show_done`], invoking `on_next` under the queue lock with
    /// the next oldest waiting item (or `None` if the queue is empty).
    pub(super) fn show_done_with(&self, on_next: impl FnOnce(Option<&T>)) {
        let wake_waiters = {
            let mut state = self.0.lock();
            state.sent += 1;
            state.shows_done += 1;
            self.0.sent_atomic.store(state.sent, Ordering::Release);
            on_next(state.waiting.front());
            state.waiters > 0
        };
        self.0.moved.notify_all();
        if wake_waiters {
            self.0.waiter_wake.notify_all();
        }
    }
}

impl<T> Drop for Taker<'_, T> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.ended = true;
        self.0.ended_atomic.store(true, Ordering::Release);
        drop(state);
        self.0.moved.notify_all();
        self.0.waiter_wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait that gives up after four slices of 5 ms, and one that never does.
    const SHORT: Patience = Patience {
        slice: Duration::from_millis(5),
        limit: 4,
    };
    const FOR_EVER: Patience = Patience {
        slice: Duration::from_millis(5),
        limit: 0,
    };

    /// Nothing the sender may wait for moves.
    fn still() -> u64 {
        0
    }

    fn unsaid(_: u64, _: u64) {}

    #[test]
    fn what_is_published_is_taken_in_the_order_it_was_published() {
        let sends = Sends::new();
        for i in 0..5u64 {
            assert_eq!(sends.publish(i), Ok(i + 1));
        }
        let taker = sends.taker();
        for i in 0..5u64 {
            assert_eq!(taker.take(), i);
            // Taken is not sent.
            assert_eq!(sends.unsent(), 5 - i);
            taker.sent();
            assert_eq!(sends.unsent(), 4 - i);
        }
        // With the two ends on threads of their own.
        let sends = Sends::new();
        let taken = std::thread::scope(|scope| {
            let taken = scope.spawn(|| {
                let taker = sends.taker();
                let mut taken = Vec::new();
                while taken.len() < 2000 {
                    taken.push(taker.take());
                    taker.sent();
                }
                taken
            });
            for i in 0..2000u32 {
                sends.publish(i).unwrap();
            }
            taken.join().unwrap()
        });
        assert!(taken.iter().copied().eq(0..2000));
    }

    #[test]
    fn the_bound_stops_whoever_publishes_until_one_is_sent() {
        let sends = Sends::new();
        // Nothing published, then one: room for a second.
        assert_eq!(sends.wait_room(2, SHORT, still, unsaid), Ok(Duration::ZERO));
        sends.publish('a').unwrap();
        assert_eq!(sends.wait_room(2, SHORT, still, unsaid), Ok(Duration::ZERO));
        sends.publish('b').unwrap();
        // Two, and nobody takes: no room comes, and the wait says so.
        assert_eq!(sends.wait_room(2, SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 2, slices: 4 }));
        // (A bound of nothing is a bound of one.)
        assert_eq!(sends.wait_room(0, SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 2, slices: 4 }));
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| sends.wait_room(2, FOR_EVER, still, unsaid));
            let taker = sends.taker();
            assert_eq!(taker.take(), 'a');
            // Taken and not sent: it still holds what it was published with.
            std::thread::sleep(Duration::from_millis(40));
            assert!(!waiting.is_finished());
            taker.sent();
            let waited = waiting.join().unwrap().expect("room, once one was sent");
            assert!(waited > Duration::ZERO);
            assert_eq!(sends.unsent(), 1);
        });
    }

    #[test]
    fn everything_published_is_sent_before_a_wait_for_it_returns() {
        let sends = Sends::new();
        // Nothing was ever published: nothing to wait for, and no lock taken.
        assert!(sends.never());
        assert_eq!(sends.wait_sent(SHORT, still, unsaid), Ok(Duration::ZERO));
        for i in 0..3 {
            sends.publish(i).unwrap();
        }
        assert!(!sends.never());
        let taker = sends.taker();
        // Two of the three sent: not all.
        for _ in 0..2 {
            taker.take();
            taker.sent();
        }
        assert_eq!(sends.wait_sent(SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 1, slices: 4 }));
        // The third taken and not sent: still not all.
        assert_eq!(taker.take(), 2);
        assert_eq!(sends.wait_sent(SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 1, slices: 4 }));
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| sends.wait_sent(FOR_EVER, still, unsaid));
            std::thread::sleep(Duration::from_millis(40));
            assert!(!waiting.is_finished());
            taker.sent();
            assert!(waiting.join().unwrap().is_ok());
        });
        assert_eq!(sends.unsent(), 0);
        assert_eq!(sends.wait_sent(SHORT, still, unsaid), Ok(Duration::ZERO));
    }

    #[test]
    fn a_sender_that_is_gone_is_told_to_whoever_waits_for_it() {
        let sends = Sends::new();
        sends.publish(1).unwrap();
        sends.publish(2).unwrap();
        std::thread::scope(|scope| {
            // It sends one, takes the next and fails.
            let sender = scope.spawn(|| {
                let taker = sends.taker();
                taker.take();
                taker.sent();
                taker.take();
                std::panic::resume_unwind(Box::new("the sender's own failure"));
            });
            assert!(sender.join().is_err());
        });
        // Nobody waits for ever, and nothing more is published.
        assert_eq!(sends.wait_sent(FOR_EVER, still, unsaid), Err(Stuck::Ended { unsent: 1 }));
        assert_eq!(sends.wait_room(1, FOR_EVER, still, unsaid), Err(Stuck::Ended { unsent: 1 }));
        assert_eq!(sends.publish(3), Err(Stuck::Ended { unsent: 1 }));
        // One that waited while it went is woken.
        let sends = Sends::new();
        sends.publish(1).unwrap();
        std::thread::scope(|scope| {
            let taker = sends.taker();
            let waiting = scope.spawn(|| sends.wait_sent(FOR_EVER, still, unsaid));
            std::thread::sleep(Duration::from_millis(40));
            assert!(!waiting.is_finished());
            drop(taker);
            assert_eq!(waiting.join().unwrap(), Err(Stuck::Ended { unsent: 1 }));
        });
        // A sender that went with everything sent left nothing to wait for.
        let sends = Sends::new();
        sends.publish(1).unwrap();
        {
            let taker = sends.taker();
            taker.take();
            taker.sent();
        }
        assert_eq!(sends.wait_sent(FOR_EVER, still, unsaid), Ok(Duration::ZERO));
    }

    #[test]
    fn a_wait_gives_up_only_when_nothing_is_sent_and_nothing_moves() {
        let sends = Sends::new();
        sends.publish(()).unwrap();
        let patience = Patience {
            slice: Duration::from_millis(5),
            limit: 3,
        };
        // What the sender waits for moves for seven looks (the card works
        // off what it has), then stands.
        let mut looks = 0u64;
        let moving = || {
            looks += 1;
            looks.min(8)
        };
        let mut said = Vec::new();
        let began = Instant::now();
        let stuck = sends.wait_sent(patience, moving, |idle, unsent| said.push((idle, unsent)));
        assert_eq!(stuck, Err(Stuck::Stalled { unsent: 1, slices: 3 }));
        // Said at the end of each slice in which nothing moved, until it gave up.
        assert_eq!(said, [(1, 1), (2, 1)]);
        assert!(looks >= 11, "{looks} looks");
        assert!(began.elapsed() >= patience.slice * 3);
    }

    /// The two threads in small: a lock that stands for the submission lock
    /// and holds the last fence value given, and the card's queue as the
    /// order of what was signalled. Whoever holds the lock either publishes
    /// (the value is given under the lock, the sender signals it) or sends
    /// by itself once everything published was sent. The sender takes
    /// neither the lock nor anything a lock holder waits with.
    #[test]
    fn fence_values_are_signalled_in_the_order_they_were_given() {
        const ROUNDS: u64 = 300;
        const MOST: u64 = 4;
        let lock = Mutex::new(0u64);
        let signalled = Mutex::new(Vec::new());
        let sends: Sends<Option<u64>> = Sends::new();
        let deepest = AtomicU64::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let taker = sends.taker();
                let mut n = 0u32;
                while let Some(value) = taker.take() {
                    // Now and then it is slow, so that the bound is met.
                    n += 1;
                    if n.is_multiple_of(16) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    signalled.lock().unwrap().push(value);
                    taker.sent();
                }
                taker.sent();
            });
            let submitting: Vec<_> = (0..2u64)
                .map(|kind| {
                    let (lock, signalled, sends, deepest) = (&lock, &signalled, &sends, &deepest);
                    scope.spawn(move || {
                        for round in 0..ROUNDS {
                            let mut last = lock.lock().unwrap();
                            if kind == 0 || round % 7 == 3 {
                                sends.wait_room(MOST, FOR_EVER, still, unsaid).unwrap();
                                *last += 1;
                                let unsent = sends.publish(Some(*last)).unwrap();
                                assert!(unsent <= MOST, "{unsent} published and not sent");
                                deepest.fetch_max(unsent, Ordering::Relaxed);
                            } else {
                                sends.wait_sent(FOR_EVER, still, unsaid).unwrap();
                                *last += 1;
                                signalled.lock().unwrap().push(*last);
                            }
                        }
                    })
                })
                .collect();
            for thread in submitting {
                thread.join().unwrap();
            }
            // The end of the model: the sender is let go.
            sends.publish(None).unwrap();
        });
        let given = *lock.lock().unwrap();
        assert_eq!(given, 2 * ROUNDS);
        let signalled = signalled.into_inner().unwrap();
        assert!(signalled.iter().copied().eq(1..=given), "every value once, in the order given");
        assert!(deepest.into_inner() >= 1);
    }

    #[test]
    fn texflicker_sync_sends_head_gate_tracks_oldest_unsent() {
        let sends: Sends<u64> = Sends::new();
        let taker = sends.taker();
        let mut gate = u64::MAX;

        // Publish N (round 10): sole unsent item -> gate clamps to 10.
        let mut head_called = false;
        assert_eq!(
            sends
                .publish_with(10, |&r| {
                    head_called = true;
                    gate = r;
                })
                .unwrap(),
            1
        );
        assert!(head_called);
        assert_eq!(gate, 10);

        // Sender pops N (now in-flight inside ExecuteCommandLists, NOT sent yet!).
        assert_eq!(taker.take(), 10);

        // Publish N+1 (round 11) and N+2 (round 12) while N is unsent:
        // gate MUST remain 10!
        head_called = false;
        assert_eq!(sends.publish_with(11, |_| head_called = true).unwrap(), 2);
        assert_eq!(sends.publish_with(12, |_| head_called = true).unwrap(), 3);
        assert!(!head_called);
        assert_eq!(gate, 10);

        // Sender finishes N -> advances gate to N+1 (11).
        taker.sent_with(|next| gate = next.copied().unwrap_or(u64::MAX));
        assert_eq!(gate, 11);

        // Sender pops & finishes N+1 -> advances gate to N+2 (12).
        assert_eq!(taker.take(), 11);
        taker.sent_with(|next| gate = next.copied().unwrap_or(u64::MAX));
        assert_eq!(gate, 12);

        // Sender pops & finishes N+2 -> queue empty, ungated (u64::MAX).
        assert_eq!(taker.take(), 12);
        taker.sent_with(|next| gate = next.copied().unwrap_or(u64::MAX));
        assert_eq!(gate, u64::MAX);
    }

    #[test]
    fn sender_fast_ring_fifo_bounds_burst_and_stuck() {
        // Basic FIFO, woke_from_idle, has_pending_fast, lock-free unsent_fast.
        let sends = Sends::new();
        assert!(sends.never());
        assert_eq!(sends.unsent_fast(), 0);
        assert_eq!(sends.wait_sent_fast(SHORT, still, unsaid), Ok(Duration::ZERO));
        assert_eq!(sends.wait_room_fast(2, SHORT, still, unsaid), Ok(Duration::ZERO));

        for i in 0..4u64 {
            assert_eq!(sends.publish_fast(i), Ok(i + 1));
            assert_eq!(sends.unsent_fast(), i + 1);
        }
        assert_eq!(sends.wait_room_fast(4, SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 4, slices: 4 }));
        assert_eq!(sends.wait_sent_fast(SHORT, still, unsaid), Err(Stuck::Stalled { unsent: 4, slices: 4 }));

        {
            let taker = sends.taker();
            for i in 0..4u64 {
                assert!(taker.has_pending_fast());
                let (v, woke) = taker.take_fast();
                assert_eq!(v, i);
                assert!(!woke, "queued burst item must not sleep");
                assert_eq!(taker.has_pending_fast(), i < 3);
                assert_eq!(sends.unsent_fast(), 4 - i);
                taker.sent_fast();
                assert_eq!(sends.unsent_fast(), 3 - i);
            }
            assert!(!taker.has_pending_fast());
            assert_eq!(sends.wait_sent_fast(SHORT, still, unsaid), Ok(Duration::ZERO));
        }
        // Taker dropped after sending all: wait_sent_fast returns Ok(ZERO), publish_fast returns Ended.
        assert_eq!(sends.wait_sent_fast(FOR_EVER, still, unsaid), Ok(Duration::ZERO));
        assert_eq!(sends.publish_fast(99), Err(Stuck::Ended { unsent: 0 }));

        // Taker dropped with unsent item: wakes waiter immediately with Stuck::Ended.
        let sends = Sends::new();
        sends.publish_fast(1u64).unwrap();
        std::thread::scope(|scope| {
            let taker = sends.taker();
            let waiting = scope.spawn(|| sends.wait_sent_fast(FOR_EVER, still, unsaid));
            std::thread::sleep(Duration::from_millis(20));
            assert!(!waiting.is_finished());
            drop(taker);
            assert_eq!(waiting.join().unwrap(), Err(Stuck::Ended { unsent: 1 }));
        });

        // Multi-threaded ordering + wake-from-idle + bound stress (4,000 items).
        const ROUNDS: u64 = 2000;
        const MOST: u64 = 4;
        let lock = Mutex::new(0u64);
        let signalled = Mutex::new(Vec::with_capacity((2 * ROUNDS) as usize));
        let sends: Sends<Option<u64>> = Sends::new();
        let woke_count = AtomicU64::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let taker = sends.taker();
                let mut n = 0u32;
                loop {
                    let (item, woke) = taker.take_fast();
                    if woke {
                        woke_count.fetch_add(1, Ordering::Relaxed);
                    }
                    let Some(value) = item else {
                        taker.sent_fast();
                        break;
                    };
                    n += 1;
                    if n.is_multiple_of(256) {
                        std::thread::yield_now();
                    }
                    signalled.lock().unwrap().push(value);
                    taker.sent_fast();
                }
            });
            let threads: Vec<_> = (0..2u64)
                .map(|kind| {
                    let (lock, signalled, sends) = (&lock, &signalled, &sends);
                    scope.spawn(move || {
                        for round in 0..ROUNDS {
                            let mut last = lock.lock().unwrap();
                            if kind == 0 || round % 7 == 3 {
                                sends.wait_room_fast(MOST, FOR_EVER, still, unsaid).unwrap();
                                *last += 1;
                                let unsent = sends.publish_fast(Some(*last)).unwrap();
                                assert!(unsent <= MOST, "{unsent} > {MOST}");
                            } else {
                                sends.wait_sent_fast(FOR_EVER, still, unsaid).unwrap();
                                *last += 1;
                                signalled.lock().unwrap().push(*last);
                            }
                        }
                    })
                })
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            sends.publish_fast(None).unwrap();
        });
        let given = *lock.lock().unwrap();
        assert_eq!(given, 2 * ROUNDS);
        let signalled = signalled.into_inner().unwrap();
        assert!(signalled.iter().copied().eq(1..=given), "fast ring order violated");
    }

    #[test]
    fn present_overlap_wait_shows_unblocks_before_trailing_runs_and_preserves_fifo() {
        #[derive(Debug, PartialEq, Eq)]
        enum Item {
            Run(u64),
            Show(u64),
        }

        let sends = Sends::new();
        for id in 1..=4 {
            sends.publish(Item::Run(id)).unwrap();
        }
        sends.publish_show(Item::Show(1)).unwrap();
        // Model Frame N+1 preparing 18 submissions behind Show(1) while Show(1)
        // has not finished yet.
        for id in 100..118 {
            sends.publish(Item::Run(id)).unwrap();
        }
        assert_eq!(sends.unsent(), 23);

        let executed = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| sends.wait_shows(FOR_EVER, still, unsaid));
            let taker = sends.taker();

            // Drain Frame N runs and start Show(1).
            for id in 1..=4 {
                let item = taker.take();
                assert_eq!(item, Item::Run(id));
                executed.lock().unwrap().push(item);
                taker.sent();
            }
            let show1 = taker.take();
            assert_eq!(show1, Item::Show(1));
            // Waiter must stay blocked while Show(1) is still in flight.
            std::thread::sleep(Duration::from_millis(25));
            assert!(!waiter.is_finished(), "wait_shows returned before Show(1) finished");
            executed.lock().unwrap().push(show1);
            taker.show_done();

            // All 18 Frame N+1 runs are still queued behind Show(1), yet
            // wait_shows MUST unblock immediately without waiting for them.
            waiter.join().unwrap().expect("wait_shows must unblock on show_done");
            assert_eq!(sends.unsent(), 18);
            assert_eq!(
                sends.wait_sent(SHORT, still, unsaid),
                Err(Stuck::Stalled { unsent: 18, slices: 4 }),
                "trailing Runs remain queued while Show(1) already completed"
            );

            // Publish Show(2) behind the 18 trailing Runs and drain everything.
            sends.publish_show(Item::Show(2)).unwrap();
            for id in 100..118 {
                let item = taker.take();
                assert_eq!(item, Item::Run(id));
                executed.lock().unwrap().push(item);
                taker.sent();
            }
            let show2 = taker.take();
            assert_eq!(show2, Item::Show(2));
            executed.lock().unwrap().push(show2);
            taker.show_done();
            assert_eq!(sends.wait_sent(SHORT, still, unsaid), Ok(Duration::ZERO));
        });

        let expected: Vec<Item> = (1..=4)
            .map(Item::Run)
            .chain(std::iter::once(Item::Show(1)))
            .chain((100..118).map(Item::Run))
            .chain(std::iter::once(Item::Show(2)))
            .collect();
        assert_eq!(executed.into_inner().unwrap(), expected);
    }

    #[test]
    fn present_overlap_backpressure_stall_and_teardown_drain() {
        // Fresh queue: wait_shows is a zero-cost no-op.
        let sends: Sends<u64> = Sends::new();
        assert_eq!(sends.wait_shows(SHORT, still, unsaid), Ok(Duration::ZERO));

        // Published show with no consumer stalls cleanly.
        sends.publish_show(1).unwrap();
        assert_eq!(
            sends.wait_shows(SHORT, still, unsaid),
            Err(Stuck::Stalled { unsent: 1, slices: 4 })
        );

        // Sender dropping (unwind/teardown) wakes wait_shows with Stuck::Ended.
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| sends.wait_shows(FOR_EVER, still, unsaid));
            let taker = sends.taker();
            assert_eq!(taker.take(), 1);
            std::thread::sleep(Duration::from_millis(15));
            drop(taker);
            assert_eq!(waiter.join().unwrap(), Err(Stuck::Ended { unsent: 1 }));
        });

        // Full teardown drain (`wait_sent`) waits for both Show and trailing Run.
        let sends = Sends::new();
        sends.publish_show(10).unwrap();
        sends.publish(11).unwrap();
        std::thread::scope(|scope| {
            let teardown = scope.spawn(|| sends.wait_sent(FOR_EVER, still, unsaid));
            let taker = sends.taker();
            assert_eq!(taker.take(), 10);
            taker.show_done();
            // Still blocked on trailing Run(11).
            std::thread::sleep(Duration::from_millis(20));
            assert!(!teardown.is_finished());
            assert_eq!(taker.take(), 11);
            taker.sent();
            teardown.join().unwrap().expect("teardown drain completes after Run(11)");
        });
    }

    #[test]
    fn present_overlap_reflex_pcl_marker_order_20_frames() {
        #[derive(Debug, PartialEq, Eq)]
        enum Ev {
            SimStart(u64),
            SimEnd(u64),
            RenderSubmit(u64),
            RunExec(u64, u64),
            CopyExec(u64),
            PresentStart(u64),
            PresentEnd(u64),
        }

        enum Msg {
            Run(u64, u64),
            Show(u64),
            Stop,
        }

        const FRAMES: u64 = 20;
        const RUNS_PER_FRAME: u64 = 12;

        let sends = Sends::new();
        let events = std::sync::Mutex::new(Vec::<Ev>::new());
        // Frame 1's SIMULATION_START precedes Frame 1's present.
        events.lock().unwrap().push(Ev::SimStart(1));

        std::thread::scope(|scope| {
            let sender = scope.spawn(|| {
                let taker = sends.taker();
                loop {
                    match taker.take() {
                        Msg::Run(frame, idx) => {
                            events.lock().unwrap().push(Ev::RunExec(frame, idx));
                            taker.sent();
                        }
                        Msg::Show(frame) => {
                            events.lock().unwrap().push(Ev::CopyExec(frame));
                            events.lock().unwrap().push(Ev::PresentStart(frame));
                            // Simulate DXGI Present duration while submit prepares Frame+1.
                            std::thread::sleep(Duration::from_millis(1));
                            events.lock().unwrap().push(Ev::PresentEnd(frame));
                            events.lock().unwrap().push(Ev::SimStart(frame + 1));
                            taker.show_done();
                        }
                        Msg::Stop => {
                            taker.sent();
                            break;
                        }
                    }
                }
            });

            // victory-submit loop: prepare Frame f runs, wait ONLY for Show(f-1),
            // emit SimEnd(f)+RenderSubmit(f), publish Show(f), immediately move to Frame f+1.
            for frame in 1..=FRAMES {
                for r in 0..RUNS_PER_FRAME {
                    sends.wait_room(32, FOR_EVER, still, unsaid).unwrap();
                    sends.publish(Msg::Run(frame, r)).unwrap();
                }
                sends.wait_shows(FOR_EVER, still, unsaid).unwrap();
                {
                    let mut log = events.lock().unwrap();
                    log.push(Ev::SimEnd(frame));
                    log.push(Ev::RenderSubmit(frame));
                }
                sends.publish_show(Msg::Show(frame)).unwrap();
            }
            sends.publish(Msg::Stop).unwrap();
            sends.wait_sent(FOR_EVER, still, unsaid).unwrap();
            sender.join().unwrap();
        });

        let log = events.into_inner().unwrap();
        // 1) Verify strict Reflex PCL marker order across all 20 frames.
        let pcl: Vec<&Ev> = log
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Ev::SimStart(_) | Ev::SimEnd(_) | Ev::RenderSubmit(_) | Ev::PresentStart(_) | Ev::PresentEnd(_)
                )
            })
            .collect();
        let mut expected_pcl = Vec::new();
        for f in 1..=FRAMES {
            expected_pcl.push(Ev::SimStart(f));
            expected_pcl.push(Ev::SimEnd(f));
            expected_pcl.push(Ev::RenderSubmit(f));
            expected_pcl.push(Ev::PresentStart(f));
            expected_pcl.push(Ev::PresentEnd(f));
        }
        expected_pcl.push(Ev::SimStart(FRAMES + 1));
        assert_eq!(pcl.len(), expected_pcl.len());
        for (got, want) in pcl.into_iter().zip(expected_pcl.iter()) {
            assert_eq!(got, want, "PCL marker order violated");
        }

        // 2) Verify strict FIFO GPU execution order: Run(f) < Copy(f) < Present(f) < Run(f+1).
        let gpu: Vec<&Ev> = log
            .iter()
            .filter(|e| matches!(e, Ev::RunExec(_, _) | Ev::CopyExec(_) | Ev::PresentStart(_) | Ev::PresentEnd(_)))
            .collect();
        let mut expected_gpu = Vec::new();
        for f in 1..=FRAMES {
            for r in 0..RUNS_PER_FRAME {
                expected_gpu.push(Ev::RunExec(f, r));
            }
            expected_gpu.push(Ev::CopyExec(f));
            expected_gpu.push(Ev::PresentStart(f));
            expected_gpu.push(Ev::PresentEnd(f));
        }
        assert_eq!(gpu.len(), expected_gpu.len());
        for (got, want) in gpu.into_iter().zip(expected_gpu.iter()) {
            assert_eq!(got, want, "FIFO GPU execution / VALID_UNTIL_PRESENT hazard violated");
        }
    }

    #[test]
    fn r10_mega_fast_sends_publish_show_and_take_fast_fifo_no_deadlock() {
        #[derive(Debug, PartialEq, Eq)]
        enum Msg {
            Run(u64, u64),
            Show(u64),
            Stop,
        }
        const FRAMES: u64 = 16;
        const RUNS: u64 = 6;
        let sends = Sends::new();
        let order = std::sync::Mutex::new(Vec::<(bool, u64, u64)>::new());

        std::thread::scope(|scope| {
            let consumer = scope.spawn(|| {
                let taker = sends.taker();
                loop {
                    let (msg, _woke) = taker.take_fast();
                    match msg {
                        Msg::Run(f, r) => {
                            order.lock().unwrap().push((false, f, r));
                            taker.sent_fast();
                        }
                        Msg::Show(f) => {
                            order.lock().unwrap().push((true, f, 0));
                            taker.show_done();
                        }
                        Msg::Stop => {
                            taker.sent_fast();
                            break;
                        }
                    }
                }
            });

            for f in 1..=FRAMES {
                for r in 0..RUNS {
                    sends.wait_room_fast(8, FOR_EVER, still, unsaid).unwrap();
                    sends.publish_fast(Msg::Run(f, r)).unwrap();
                }
                sends.wait_shows(FOR_EVER, still, unsaid).unwrap();
                sends.publish_show(Msg::Show(f)).unwrap();
                if f % 4 == 0 {
                    // Exercise wake-from-idle specifically on Show + wait_sent_fast.
                    sends.wait_sent_fast(FOR_EVER, still, unsaid).unwrap();
                }
            }
            sends.publish_fast(Msg::Stop).unwrap();
            sends.wait_sent_fast(FOR_EVER, still, unsaid).unwrap();
            consumer.join().unwrap();
        });

        let got = order.into_inner().unwrap();
        let mut want = Vec::new();
        for f in 1..=FRAMES {
            for r in 0..RUNS {
                want.push((false, f, r));
            }
            want.push((true, f, 0));
        }
        assert_eq!(got, want, "VICTORY_SENDER_FAST + VICTORY_PRESENT_OVERLAP FIFO violated");
        assert_eq!(sends.unsent_fast(), 0);
    }
}
