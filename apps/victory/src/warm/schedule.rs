//! `VICTORY_PRELOAD_SCHEDULE=1` (off by default): the order in which a preload makes its pipelines,
//! and how the work is handed to its threads.
//!
//! Port of Darner PR #266 (`a1dde3c` / `83fb39f`, `Jesper-A`, GPL-3.0-or-later).
//!
//! Without it the pipelines go in their old order, and the library step gives each thread a fixed
//! stripe (`skip(t).step_by(threads)`), so the thread that drew the slow ones ends last while the
//! others idle. With it the pipelines that took a second or more on an earlier pass
//! (`slow-pipelines.txt`, `<key> <ms>`) go first, the longest first, the unknown ones after them in
//! their old order, and threads take the next chunk when they are free.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pipelines per chunk among those known to be slow: one takes seconds, and the last chunks
/// should be small so that the tail is short.
pub const SLOW_CHUNK: usize = 4;
/// Pipelines per chunk among the others: `known::make` reads the pipeline book once per call, so
/// these (hundreds a second from the driver's cache) are taken in larger chunks.
pub const REST_CHUNK: usize = 64;

/// Whether `VICTORY_PRELOAD_SCHEDULE=1` is set.
pub fn on() -> bool {
    std::env::var_os("VICTORY_PRELOAD_SCHEDULE").is_some_and(|v| v == "1")
}

/// The milliseconds `slow-pipelines.txt` (`text`) holds for each key (lines `<key> <ms>`; the
/// file is appended to by every pass, so the longest of a key's lines counts). Lines that do
/// not read are left out.
pub fn recorded_ms(text: &str) -> HashMap<&str, f64> {
    let mut ms = HashMap::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let (Some(key), Some(value)) = (words.next(), words.next()) else {
            continue;
        };
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        if value.is_finite() {
            let at = ms.entry(key).or_insert(value);
            *at = at.max(value);
        }
    }
    ms
}

/// Puts the items with a recorded time first, the longest first; the others keep their order
/// after them, and so do items of the same time (the sort is stable). Returns how many have a
/// time.
pub fn slow_first<T>(items: &mut [T], ms: impl Fn(&T) -> Option<f64>) -> usize {
    items.sort_by(|a, b| match (ms(a), ms(b)) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    });
    items.iter().take_while(|item| ms(item).is_some()).count()
}

/// The chunks of `0..len` that threads take in turn: the first `slow` items in chunks of
/// `slow_chunk`, the rest in chunks of `rest_chunk`. Together they cover every place once.
pub fn chunks(len: usize, slow: usize, slow_chunk: usize, rest_chunk: usize) -> Vec<Range<usize>> {
    let (slow, slow_chunk, rest_chunk) = (slow.min(len), slow_chunk.max(1), rest_chunk.max(1));
    let mut out = Vec::new();
    for (from, to, step) in [(0, slow, slow_chunk), (slow, len, rest_chunk)] {
        let mut at = from;
        while at < to {
            out.push(at..(at + step).min(to));
            at += step;
        }
    }
    out
}

/// Chunks handed out one by one, to whichever thread asks.
pub struct Queue {
    chunks: Vec<Range<usize>>,
    next: AtomicUsize,
}

impl Queue {
    pub fn new(chunks: Vec<Range<usize>>) -> Queue {
        Queue {
            chunks,
            next: AtomicUsize::new(0),
        }
    }

    /// The next chunk, or none when all are taken.
    pub fn take(&self) -> Option<Range<usize>> {
        self.chunks.get(self.next.fetch_add(1, Ordering::Relaxed)).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_ms_keeps_the_longest_and_skips_bad_lines() {
        let text = "\nab 1500\ncd 2000\nab 4000\nnot-a-time x\nlonely\nef nan\n";
        let ms = recorded_ms(text);
        assert_eq!(ms.len(), 2);
        assert_eq!(ms["ab"], 4000.0);
        assert_eq!(ms["cd"], 2000.0);
    }

    #[test]
    fn known_slow_go_first_longest_first_and_ties_and_unknown_keep_order() {
        // (name, recorded ms)
        let mut items = [
            ("a", None),
            ("b", Some(2000.0)),
            ("c", None),
            ("d", Some(9000.0)),
            ("e", Some(2000.0)),
            ("f", Some(1000.0)),
        ];
        let known = slow_first(&mut items, |i| i.1);
        assert_eq!(known, 4);
        let names: Vec<&str> = items.iter().map(|i| i.0).collect();
        assert_eq!(names, ["d", "b", "e", "f", "a", "c"]);
    }

    #[test]
    fn slow_first_with_nothing_recorded_changes_nothing() {
        let mut items = [3, 1, 2];
        assert_eq!(slow_first(&mut items, |_| None), 0);
        assert_eq!(items, [3, 1, 2]);
    }

    #[test]
    fn chunks_cover_every_place_once() {
        for (len, slow) in [(0, 0), (1, 0), (1, 1), (10, 3), (10, 10), (11, 0), (200, 7), (200, 500)] {
            let mut seen = vec![0u8; len];
            for range in chunks(len, slow, 4, 64) {
                assert!(!range.is_empty());
                for i in range {
                    seen[i] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "len {len} slow {slow}");
        }
    }

    #[test]
    fn slow_ones_are_in_small_chunks() {
        let all = chunks(100, 10, 4, 64);
        assert_eq!(all, [0..4, 4..8, 8..10, 10..74, 74..100]);
    }

    #[test]
    fn queue_hands_out_every_chunk_once_to_many_threads() {
        let len = 5000;
        let queue = Queue::new(chunks(len, 300, SLOW_CHUNK, REST_CHUNK));
        let seen: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    while let Some(range) = queue.take() {
                        for i in range {
                            seen[i].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1));
        assert!(queue.take().is_none());
    }
}
