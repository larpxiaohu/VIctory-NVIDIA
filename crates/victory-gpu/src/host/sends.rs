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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

struct State<T> {
    /// Published and not taken yet, oldest first.
    waiting: VecDeque<T>,
    /// How many were published, and how many of them were sent.
    published: u64,
    sent: u64,
    /// The taking end is gone: nothing more will be sent.
    ended: bool,
}

/// See the module's text.
pub(super) struct Sends<T> {
    state: Mutex<State<T>>,
    /// Something was published, taken or sent, or the taking end ended.
    moved: Condvar,
    /// Whether anything was ever published. Until then nobody has anything
    /// to wait for and no wait takes the lock, so a run that never publishes
    /// is as one without this.
    ever: AtomicBool,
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
                ended: false,
            }),
            moved: Condvar::new(),
            ever: AtomicBool::new(false),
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
    pub(super) fn publish(&self, item: T) -> Result<u64, Stuck> {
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
        drop(state);
        self.moved.notify_all();
        Ok(unsent)
    }

    /// The taking end, for the one thread that sends.
    pub(super) fn taker(&self) -> Taker<'_, T> {
        Taker(self)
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
    pub(super) fn sent(&self) {
        self.0.lock().sent += 1;
        self.0.moved.notify_all();
    }
}

impl<T> Drop for Taker<'_, T> {
    fn drop(&mut self) {
        self.0.lock().ended = true;
        self.0.moved.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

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
}
