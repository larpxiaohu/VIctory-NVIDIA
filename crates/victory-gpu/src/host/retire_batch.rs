use std::collections::VecDeque;
use std::sync::{Mutex, mpsc};

/// Producers publish in FIFO order as soon as the previous slot owner is
/// displaced. Only collectors take the mutex. A collector moves a whole
/// eligible prefix out before running any destructors (which may reenter).
pub(super) struct Queue<T> {
    send: mpsc::Sender<(u64, T)>,
    collect: Mutex<Reader<T>>,
}

struct Reader<T> {
    receive: mpsc::Receiver<(u64, T)>,
    front: Option<(u64, T)>,
    pending: VecDeque<(u64, T)>,
    ordered: bool,
}

/// Moves every entry with `at <= finished` from `entries` into `done`, keeping
/// arrival order in both groups without dropping anything under the caller's
/// lock. Uses a prefix fast path while `ordered` holds and automatically
/// recovers `ordered = true` once the remaining queue is non-decreasing.
/// (Ported from Darner PR #81 `412a0ec` by `ALeCs1080`, GPL-3.0-or-later.)
pub(super) fn select_ready_deque<T>(
    entries: &mut VecDeque<(u64, T)>,
    ordered: &mut bool,
    finished: u64,
    done: &mut Vec<T>,
) {
    if *ordered {
        let n = entries.iter().take_while(|(at, _)| *at <= finished).count();
        if n > 0 {
            done.extend(entries.drain(..n).map(|(_, obj)| obj));
        }
        return;
    }
    *ordered = true;
    let mut last_kept: Option<u64> = None;
    for _ in 0..entries.len() {
        let Some((at, obj)) = entries.pop_front() else { break };
        if at <= finished {
            done.push(obj);
        } else {
            if last_kept.is_some_and(|prev| prev > at) {
                *ordered = false;
            }
            last_kept = Some(at);
            entries.push_back((at, obj));
        }
    }
}

impl<T> Queue<T> {
    pub(super) fn new() -> Self {
        let (send, receive) = mpsc::channel();
        Self {
            send,
            collect: Mutex::new(Reader {
                receive,
                front: None,
                pending: VecDeque::new(),
                ordered: true,
            }),
        }
    }

    pub(super) fn push(&self, at: u64, object: T) {
        self.send.send((at, object)).expect("retirement queue owns its receiver");
    }

    pub(super) fn ready(&self, finished: u64) -> Vec<T> {
        let mut reader = self.collect.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = Vec::new();
        while let Some((at, object)) = reader.front.take().or_else(|| reader.receive.try_recv().ok()) {
            if at > finished {
                reader.front = Some((at, object));
                break;
            }
            done.push(object);
        }
        done
    }

    /// Drains all currently queued entries whose `at <= finished`, even when
    /// an out-of-order entry with a higher `at` arrived earlier.
    pub(super) fn ready_unordered(&self, finished: u64) -> Vec<T> {
        let mut reader = self.collect.lock().unwrap_or_else(|e| e.into_inner());
        let Reader { receive, front, pending, ordered } = &mut *reader;
        if let Some(item) = front.take() {
            if pending.back().is_some_and(|(at, _)| *at > item.0) {
                *ordered = false;
            }
            pending.push_back(item);
        }
        while let Ok(item) = receive.try_recv() {
            if pending.back().is_some_and(|(at, _)| *at > item.0) {
                *ordered = false;
            }
            pending.push_back(item);
        }
        let mut done = Vec::new();
        select_ready_deque(pending, ordered, finished, &mut done);
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn retire_batch_concurrent_last_reference_waits_for_its_fence() {
        use std::sync::{Arc, Barrier, atomic::{AtomicU64, Ordering::SeqCst}};

        struct Resource<'a> {
            at: u64,
            id: u64,
            completed: &'a AtomicU64,
            freed: &'a AtomicU64,
        }
        impl Drop for Resource<'_> {
            fn drop(&mut self) {
                assert!(self.completed.load(SeqCst) >= self.at);
                assert_eq!(self.freed.fetch_add(1, SeqCst), self.id);
            }
        }
        let completed = AtomicU64::new(0);
        let counts: [AtomicU64; 4] = Default::default();
        let barrier = Barrier::new(5);
        let queue = Queue::new();
        std::thread::scope(|scope| {
            for freed in &counts {
                let (queue, barrier, completed) = (&queue, &barrier, &completed);
                scope.spawn(move || {
                    barrier.wait();
                    for id in 0..2048 {
                        let at = completed.load(SeqCst).saturating_add(id % 7);
                        queue.push(at, Arc::new(Resource { at, id, completed, freed }));
                    }
                });
            }
            barrier.wait();
            for at in 0..256 {
                completed.store(at, SeqCst);
                drop(queue.ready(at));
                std::thread::yield_now();
            }
        });
        completed.store(u64::MAX, SeqCst);
        drop(queue.ready(u64::MAX));
        assert!(counts.iter().all(|n| n.load(SeqCst) == 2048));
    }

    #[test]
    fn retire_batch_matches_fifo_at_every_completion() {
        for seed in 1..=64 {
            let mut state = seed;
            let mut sample = || {
                state = u64::wrapping_add(u64::wrapping_mul(state, 6364136223846793005), 1);
                state >> 32
            };
            let mut held = [None; 24];
            let mut baseline = VecDeque::new();
            let queue = Queue::new();
            let mut finished = 0;
            for i in 0..4096 {
                if sample() % 4 == 0 {
                    finished += sample() % 4;
                    let mut expected = Vec::new();
                    while baseline.front().is_some_and(|&(at, _)| at <= finished) {
                        expected.push(baseline.pop_front().unwrap().1);
                    }
                    assert_eq!(queue.ready(finished), expected);
                } else {
                    let slot = &mut held[(sample() % 24) as usize];
                    let next = (sample() % 3 != 0).then_some(i);
                    if let Some(old) = std::mem::replace(slot, next) {
                        let at = finished + sample() % 32;
                        baseline.push_back((at, old));
                        queue.push(at, old);
                    }
                }
            }
            assert_eq!(queue.ready(u64::MAX), baseline.into_iter().map(|(_, id)| id).collect::<Vec<_>>());
        }
    }

    #[test]
    fn ready_unordered_releases_eligible_items_behind_out_of_order_head() {
        let queue = Queue::new();
        for (at, id) in [(120, 'a'), (100, 'b'), (140, 'c'), (110, 'd'), (130, 'e'), (110, 'f')] {
            queue.push(at, id);
        }
        assert!(queue.ready_unordered(99).is_empty());
        assert_eq!(queue.ready_unordered(110), vec!['b', 'd', 'f']);
        assert_eq!(queue.ready_unordered(130), vec!['a', 'e']);
        // After draining 130, only (140, 'c') remains -> ordered fast path recovered.
        queue.push(139, 'g');
        assert_eq!(queue.ready_unordered(140), vec!['c', 'g']);
        assert!(queue.ready_unordered(u64::MAX).is_empty());
    }

    #[test]
    fn select_ready_deque_matches_partition_for_small_sequences() {
        for code in 0usize..4usize.pow(5) {
            let mut entries = VecDeque::new();
            let mut ordered = true;
            let mut expected = Vec::new();
            for i in 0..5 {
                let at = ((code >> (2 * i)) & 3) as u64;
                if entries.back().is_some_and(|(prev, _)| *prev > at) {
                    ordered = false;
                }
                entries.push_back((at, i));
                expected.push((at, i));
            }
            for finished in 0..4 {
                let (ready, waiting): (Vec<_>, Vec<_>) = expected.into_iter().partition(|(at, _)| *at <= finished);
                let mut done = Vec::new();
                select_ready_deque(&mut entries, &mut ordered, finished, &mut done);
                let want: Vec<usize> = ready.into_iter().map(|(_, id)| id).collect();
                assert_eq!(done, want);
                assert!(entries.iter().eq(waiting.iter()));
                assert_eq!(ordered, waiting.windows(2).all(|p| p[0].0 <= p[1].0));
                expected = waiting;
            }
        }
    }
}
