//! CHECK (`VICTORY_MARKS_CHECK=1`; off by default, flippable while the title
//! runs with `VICTORY_AB`): marks are not honoured, every piece is compared
//! in full as without marks, and what honouring would have done is counted
//! by cause. The compare writes its counters and a ring of pieces into the
//! `missed` buffer (PC memory, layout in [`super`]); [`read_back`] reads them
//! where the compare's results are read anyway (no submission of its own),
//! and once a second one line gives every count:
//! - `honoured missed`: would have been honoured, mark 0, but the piece
//!   differs: a write honouring would lose. Must stay 0.
//! - `skippable`: would have been honoured, mark 0, the piece the same: the
//!   gain, with the card time the honoured compare would save (estimated).
//! - marked equal / changed, mode-1 set, full changed: the other card counts.
//! - unsure added / compared ([`super::UNSURE_ADDED`]), incomplete pipelines
//!   and root-limit fallbacks since the start ([`super::INCOMPLETE_PIPELINES`],
//!   [`super::ROOT_LIMIT_FALLBACKS`]).
//!
//! The ring's first [`KEPT`] entries with a cause (copy, piece, cause, and the
//! pipeline that last declared a marked range of the copy, if one was noted
//! with [`note_pipeline`]) are kept and logged once each, for diagnosis.
//!
//! The card's counters only grow (wrapping): what is read is the difference
//! to the last reading, which every call makes, CHECK on or off, so that
//! turning CHECK on counts from then on only.

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use super::{
    CAUSE_HONOURED_MISSED, CAUSE_UNSURE, INCOMPLETE_PIPELINES, MISSED, MISSED_COUNTERS, MISSED_ENTRY_DWORDS,
    MISSED_FULL_CHANGED, MISSED_HONOURED, MISSED_MARKED_CHANGED, MISSED_MARKED_EQUAL, MISSED_MODE1_SET, MISSED_RING,
    MISSED_RING_AT, MISSED_SKIPPABLE, ROOT_LIMIT_FALLBACKS, UNSURE_ADDED, UNSURE_COMPARED,
};

/// Whether CHECK is on (`VICTORY_MARKS_CHECK=1`; through `VICTORY_AB` when it
/// names it).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_MARKS_CHECK")
}

/// Ring entries kept for diagnosis, the first ones with a cause.
pub(crate) const KEPT: usize = 64;

/// Bytes the compare goes over in a millisecond of card time (E: design
/// section 11, 2,069 MB in 4.8 ms on the heavy scene): what a skipped piece
/// saves.
const COMPARE_BYTES_PER_MS: f64 = 2_069.0e6 / 4.8;

/// One ring entry kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Missed {
    /// The copy (`Shadow::id`, low 32 bits).
    pub(crate) copy: u32,
    pub(crate) piece: u32,
    /// `CAUSE_*`.
    pub(crate) cause: u32,
    /// The pipeline that last declared a marked range of the copy, if noted.
    pub(crate) pipeline: Option<u64>,
}

/// What a reading of the `missed` buffer found new.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// The card's counters, by `MISSED_*`.
    pub(crate) card: [u64; MISSED_COUNTERS],
    /// Ring entries put since the last reading.
    pub(crate) ring: u64,
    /// Of those, entries written over before they were read.
    pub(crate) ring_lost: u64,
}

/// The counts since the last reading, the counts of the second under way,
/// and the totals of the start.
#[derive(Debug)]
pub(crate) struct Tally {
    /// The last reading's counters and ring cursor (none before the first).
    last: Option<[u32; MISSED_COUNTERS + 1]>,
    /// This second's counts and readings.
    pub(crate) second: Counts,
    pub(crate) readings: u64,
    /// Since the start (CHECK on).
    pub(crate) total: Counts,
    /// The host's unsure counters at the last line.
    unsure_at: (u64, u64),
    /// Kept ring entries.
    pub(crate) kept: Vec<Missed>,
    /// When the last line was logged.
    line_at: Option<std::time::Instant>,
}

impl Tally {
    pub(crate) const fn new() -> Tally {
        Tally {
            last: None,
            second: Counts { card: [0; MISSED_COUNTERS], ring: 0, ring_lost: 0 },
            readings: 0,
            total: Counts { card: [0; MISSED_COUNTERS], ring: 0, ring_lost: 0 },
            unsure_at: (0, 0),
            kept: Vec::new(),
            line_at: None,
        }
    }

    /// Takes a reading of the `missed` buffer (`missed.len() == MISSED`).
    /// `counting`: CHECK is on (else only the reading is remembered).
    /// `pipeline_of`: the pipeline noted for a copy. Gives the entries newly
    /// kept.
    pub(crate) fn take(&mut self, missed: &[u32], counting: bool, pipeline_of: impl Fn(u32) -> Option<u64>) -> Vec<Missed> {
        assert_eq!(missed.len(), MISSED);
        let mut now = [0u32; MISSED_COUNTERS + 1];
        now.copy_from_slice(&missed[..=MISSED_RING_AT]);
        let Some(last) = self.last.replace(now) else {
            // The card counted before anyone looked: from here on.
            return Vec::new();
        };
        if !counting {
            return Vec::new();
        }
        let mut new = Counts::default();
        for (n, card) in new.card.iter_mut().enumerate() {
            *card = u64::from(now[n].wrapping_sub(last[n]));
        }
        let (was, cursor) = (last[MISSED_RING_AT], now[MISSED_RING_AT]);
        new.ring = u64::from(cursor.wrapping_sub(was));
        new.ring_lost = new.ring.saturating_sub(MISSED_RING as u64);
        let mut kept = Vec::new();
        // The entries still in the ring, oldest first, while there is room.
        let first = cursor.wrapping_sub((new.ring - new.ring_lost) as u32);
        let mut n = first;
        while n != cursor && self.kept.len() < KEPT {
            let at = MISSED_RING_AT + 1 + (n as usize % MISSED_RING) * MISSED_ENTRY_DWORDS;
            let (copy, piece, cause) = (missed[at], missed[at + 1], missed[at + 2]);
            if cause != 0 {
                let entry = Missed { copy, piece, cause, pipeline: pipeline_of(copy) };
                self.kept.push(entry);
                kept.push(entry);
            }
            n = n.wrapping_add(1);
        }
        for (into, from) in [&mut self.second, &mut self.total].into_iter().zip([new, new]) {
            for (a, b) in into.card.iter_mut().zip(from.card) {
                *a += b;
            }
            into.ring += from.ring;
            into.ring_lost += from.ring_lost;
        }
        self.readings += 1;
        kept
    }

    /// The line of the second under way, if a second has gone by since the
    /// last one (`now`); the second's counts start again then. `host`: the
    /// host counters now (unsure added, unsure compared, incomplete
    /// pipelines, root-limit fallbacks).
    pub(crate) fn line(&mut self, now: std::time::Instant, host: [u64; 4]) -> Option<String> {
        let at = *self.line_at.get_or_insert(now);
        let seconds = (now - at).as_secs_f64();
        if seconds < 1.0 {
            return None;
        }
        let line = format_line(&self.second, self.readings, seconds, &self.total, host, self.unsure_at);
        self.line_at = Some(now);
        self.unsure_at = (host[0], host[1]);
        self.second = Counts::default();
        self.readings = 0;
        Some(line)
    }
}

/// The card ms skipping `skippable` pieces saves (E).
pub(crate) fn saved_ms(skippable: u64) -> f64 {
    skippable as f64 * f64::from(victory_shader::emit::MARK_PIECE_BYTES) / COMPARE_BYTES_PER_MS
}

/// The 1-s line: `second`'s counts over `seconds` and `readings` compares,
/// the start's totals, the host counters (`host`, and the unsure ones at the
/// last line, `unsure_at`).
pub(crate) fn format_line(
    second: &Counts,
    readings: u64,
    seconds: f64,
    total: &Counts,
    host: [u64; 4],
    unsure_at: (u64, u64),
) -> String {
    let c = &second.card;
    let saved = saved_ms(c[MISSED_SKIPPABLE]);
    format!(
        "write marks CHECK ({seconds:.1} s, {readings} compares): honoured missed {} (must be 0; {} since the start), \
         skippable {} (~{saved:.2} ms card saved, ~{:.3} ms a compare; {} since the start), marked equal {}, \
         marked changed {}, mode-1 set {}, full changed {}, unsure added {}, unsure compared {}, incomplete pipelines {}, \
         root-limit fallbacks {}, ring {} ({} lost)",
        c[MISSED_HONOURED],
        total.card[MISSED_HONOURED],
        c[MISSED_SKIPPABLE],
        saved / readings.max(1) as f64,
        total.card[MISSED_SKIPPABLE],
        c[MISSED_MARKED_EQUAL],
        c[MISSED_MARKED_CHANGED],
        c[MISSED_MODE1_SET],
        c[MISSED_FULL_CHANGED],
        host[0].saturating_sub(unsure_at.0),
        host[1].saturating_sub(unsure_at.1),
        host[2],
        host[3],
        second.ring,
        second.ring_lost,
    )
}

/// The cause's name in the log.
pub(crate) fn cause_name(cause: u32) -> &'static str {
    match cause {
        CAUSE_HONOURED_MISSED => "honoured missed",
        CAUSE_UNSURE => "unsure",
        _ => "other",
    }
}

static TALLY: Mutex<Tally> = Mutex::new(Tally::new());

/// Per copy (`Shadow::id`, low 32 bits), the pipeline that last declared a
/// marked range of it: noted only while CHECK is on.
static PIPELINES: Mutex<Option<std::collections::HashMap<u32, u64>>> = Mutex::new(None);

/// Notes that `pipeline` (its hash) declared a marked range of copy `copy`,
/// for the kept ring entries. Nothing while CHECK is off.
pub(crate) fn note_pipeline(copy: u32, pipeline: u64) {
    if on() {
        PIPELINES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(copy, pipeline);
    }
}

/// Reads the `missed` buffer where the compare's results are read (no
/// submission of its own), counts what is new while CHECK is on, logs newly
/// kept ring entries, and once a second the line.
///
/// # Safety
/// `missed` is the mapping of the `missed` buffer, [`MISSED`] dwords, and
/// the compare whose results are being read has run. (Compares still in the
/// air may be adding to it: the counters are read as they are, and a ring
/// entry may be read half written, for diagnosis only.)
pub(crate) unsafe fn read_back(missed: *const u32) {
    let mut snapshot = [0u32; MISSED];
    for (n, d) in snapshot.iter_mut().enumerate() {
        // SAFETY: the caller's; the card writes it.
        *d = unsafe { missed.add(n).read_volatile() };
    }
    let counting = on();
    let mut tally = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let kept = tally.take(&snapshot, counting, |copy| {
        PIPELINES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|p| p.get(&copy).copied())
    });
    for m in kept {
        tracing::warn!(
            "write marks CHECK: {} piece {} of copy {:#x}, pipeline {}",
            cause_name(m.cause),
            m.piece,
            m.copy,
            m.pipeline.map_or_else(|| "unknown".to_string(), |p| format!("{p:016x}"))
        );
    }
    if !counting {
        return;
    }
    let host = [
        UNSURE_ADDED.load(Relaxed),
        UNSURE_COMPARED.load(Relaxed),
        INCOMPLETE_PIPELINES.load(Relaxed),
        ROOT_LIMIT_FALLBACKS.load(Relaxed),
    ];
    let missed_now = tally.second.card[MISSED_HONOURED];
    if let Some(line) = tally.line(std::time::Instant::now(), host) {
        if missed_now > 0 {
            tracing::warn!("{line}");
        } else {
            tracing::info!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn buffer(counters: [u32; MISSED_COUNTERS], cursor: u32) -> Vec<u32> {
        let mut b = vec![0u32; MISSED];
        b[..MISSED_COUNTERS].copy_from_slice(&counters);
        b[MISSED_RING_AT] = cursor;
        b
    }

    fn put(b: &mut [u32], n: u32, entry: [u32; 3]) {
        let at = MISSED_RING_AT + 1 + (n as usize % MISSED_RING) * MISSED_ENTRY_DWORDS;
        b[at..at + 3].copy_from_slice(&entry);
    }

    #[test]
    fn first_reading_and_check_off_only_set_the_baseline() {
        let mut t = Tally::new();
        assert!(t.take(&buffer([5, 6, 7, 8, 9, 10], 3), true, |_| None).is_empty());
        assert_eq!(t.total, Counts::default());
        // Off: remembered, not counted.
        t.take(&buffer([6, 16, 7, 8, 9, 10], 3), false, |_| None);
        assert_eq!(t.total, Counts::default());
        // On again: counts from the last reading.
        t.take(&buffer([6, 18, 8, 8, 9, 11], 3), true, |_| None);
        assert_eq!(t.total.card, [0, 2, 1, 0, 0, 1]);
        assert_eq!(t.readings, 1);
    }

    #[test]
    fn counters_count_by_cause_and_wrap() {
        let mut t = Tally::new();
        t.take(&buffer([0, u32::MAX - 1, 0, 0, 0, 0], 0), true, |_| None);
        t.take(&buffer([1, 3, 2, 3, 4, 5], 0), true, |_| None);
        assert_eq!(t.second.card, [1, 5, 2, 3, 4, 5]);
        assert_eq!(t.total.card[MISSED_HONOURED], 1);
        assert_eq!(t.total.card[MISSED_SKIPPABLE], 5);
    }

    #[test]
    fn ring_keeps_the_first_entries_with_a_cause_and_counts_lost() {
        let mut t = Tally::new();
        t.take(&buffer([0; 6], 250), true, |_| None);
        let mut b = buffer([1, 0, 0, 0, 0, 0], 253);
        put(&mut b, 250, [0x11, 4, CAUSE_HONOURED_MISSED]);
        put(&mut b, 251, [0x12, 5, 0]);
        put(&mut b, 252, [0x13, 6, CAUSE_UNSURE]);
        let kept = t.take(&b, true, |copy| (copy == 0x11).then_some(0xABCD));
        assert_eq!(
            kept,
            vec![
                Missed { copy: 0x11, piece: 4, cause: CAUSE_HONOURED_MISSED, pipeline: Some(0xABCD) },
                Missed { copy: 0x13, piece: 6, cause: CAUSE_UNSURE, pipeline: None },
            ]
        );
        assert_eq!((t.second.ring, t.second.ring_lost), (3, 0));
        // More than the ring holds since the last reading: the overwritten
        // ones are lost; the oldest still there (cursor - 255) is read first,
        // across the cursor's wrap.
        let cursor = 253u32.wrapping_add(300);
        let mut b = buffer([1, 0, 0, 0, 0, 0], cursor);
        for n in 0..MISSED_RING as u32 {
            put(&mut b, cursor.wrapping_sub(MISSED_RING as u32) + n, [0x100 + n, n, CAUSE_UNSURE]);
        }
        let kept = t.take(&b, true, |_| None);
        assert_eq!((t.second.ring, t.second.ring_lost), (303, 45));
        assert_eq!(kept.len(), KEPT - 2);
        assert_eq!(kept[0].copy, 0x100);
        assert_eq!(t.kept.len(), KEPT);
        // Full: nothing more kept.
        let mut b = buffer([1, 0, 0, 0, 0, 0], cursor + 1);
        put(&mut b, cursor, [0x999, 1, CAUSE_HONOURED_MISSED]);
        assert!(t.take(&b, true, |_| None).is_empty());
        // Cursor wrap of the u32 itself.
        let mut t = Tally::new();
        t.take(&buffer([0; 6], u32::MAX - 1), true, |_| None);
        let mut b = buffer([0; 6], 0);
        put(&mut b, u32::MAX - 1, [0x7, 1, CAUSE_UNSURE]);
        put(&mut b, u32::MAX, [0x8, 2, CAUSE_UNSURE]);
        let kept = t.take(&b, true, |_| None);
        assert_eq!(kept.iter().map(|m| m.copy).collect::<Vec<_>>(), vec![0x7, 0x8]);
    }

    #[test]
    fn the_line_once_a_second_with_every_count() {
        let mut t = Tally::new();
        let start = Instant::now();
        assert!(t.line(start, [0; 4]).is_none());
        t.take(&buffer([0; 6], 0), true, |_| None);
        t.take(&buffer([0, 1000, 3, 4, 5, 6], 2), true, |_| None);
        t.take(&buffer([0, 2000, 3, 4, 5, 6], 2), true, |_| None);
        assert!(t.line(start + Duration::from_millis(500), [10, 4, 2, 1]).is_none());
        let line = t.line(start + Duration::from_secs(1), [10, 4, 2, 1]).unwrap();
        let saved = saved_ms(2000);
        assert!((saved - 2000.0 * 65536.0 / (2069.0e6 / 4.8)).abs() < 1e-9);
        assert_eq!(
            line,
            format!(
                "write marks CHECK (1.0 s, 2 compares): honoured missed 0 (must be 0; 0 since the start), skippable 2000 \
                 (~{saved:.2} ms card saved, ~{:.3} ms a compare; 2000 since the start), marked equal 3, marked changed 4, \
                 mode-1 set 5, full changed 6, unsure added 10, unsure compared 4, incomplete pipelines 2, \
                 root-limit fallbacks 1, ring 2 (0 lost)",
                saved / 2.0
            )
        );
        // The second starts again; unsure counts are the second's, the
        // pipelines' the start's.
        assert_eq!(t.second, Counts::default());
        t.take(&buffer([2, 2000, 3, 4, 5, 6], 2), true, |_| None);
        let line = t.line(start + Duration::from_secs(2), [11, 4, 2, 1]).unwrap();
        assert!(line.contains("honoured missed 2 (must be 0; 2 since the start)"), "{line}");
        assert!(line.contains("skippable 0 (~0.00 ms card saved, ~0.000 ms a compare; 2000 since the start)"), "{line}");
        assert!(line.contains("unsure added 1, unsure compared 0, incomplete pipelines 2"), "{line}");
        assert_eq!(cause_name(CAUSE_HONOURED_MISSED), "honoured missed");
        assert_eq!(cause_name(CAUSE_UNSURE), "unsure");
    }
}
