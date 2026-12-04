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
}

impl<T> Queue<T> {
    pub(super) fn new() -> Self {
        let (send, receive) = mpsc::channel();
        Self { send, collect: Mutex::new(Reader { receive, front: None }) }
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
}
