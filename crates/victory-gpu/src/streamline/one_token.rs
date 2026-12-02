//! `VICTORY_SL_ONE_TOKEN=1` (off by default): one Streamline frame token per
//! title frame, shared by DLSS's upscaling and frame generation's present.
//!
//! Without it each feature asks `slGetNewFrameToken` with its own counter:
//! DLSS with the upscaling's id (`record`), frame generation with the present
//! number (`present_begins`, and `present_ends` for the next frame's first
//! marker). Streamline's guide asks that "the frame index provided with the
//! common constants matches the presented frame" (ProgrammingGuideDLSS_G.md,
//! 0.0). Per viewport that is met either way (DLSS's constants are on its own
//! viewport, frame generation's on its own); what differs is that the two
//! viewports' indices of one frame are unrelated. Sharing one token is an
//! experiment across the viewports, not a proven fix of the missing-tag mode.
//!
//! With it:
//! - DLSS's `record` (the thread that records the title's list) asks a token
//!   with the next index of one counter of ours ([`next_index`]) and keeps it
//!   beside the upscaling's id ([`TOKENS`], a ring of 32, atomics only).
//! - The present that tags that upscaling (`present_begins`, the presenting
//!   thread) uses the same token: it looks up the id of the scene it is about
//!   to take ([`TOKENS`]`.kept(id)`).
//! - A present with no scene of its own (a menu, a load, a movie, a present
//!   held off by the rescue with nothing new, or an upscaling whose DLSS did
//!   not run: frame generation alone) asks a token with the next index of the
//!   same counter.
//! - `present_ends` asks no token for the next frame; that frame's first
//!   marker is set at its own present, as the code already does when no
//!   simulation was marked.
//! - An upscaling with no present (two before one present) keeps a token
//!   nobody uses; the present takes the newest scene's.
//! - The counter only grows. A present can use an index lower than the one
//!   before it only where a menu's or load's present asked one while the next
//!   scene's upscaling was already recorded (a token per frame, in the order
//!   the upscalings were recorded).
//!
//! `VICTORY_SL_TOKEN_AHEAD=1` (off by default) uses the same wiring, with each
//! frame's SIMULATION_START where two counters set it ([`Ahead`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

/// One token per title frame: `VICTORY_SL_ONE_TOKEN=1`, or
/// `VICTORY_SL_TOKEN_AHEAD=1` ([`ahead`]), which uses the same wiring. Read
/// once. (The line logged says whether `VICTORY_SL_ONE_TOKEN` itself is set.)
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_SL_ONE_TOKEN").is_ok_and(|v| v.trim() == "1");
        tracing::info!(
            on,
            "Streamline frame tokens: one per title frame, shared by DLSS and frame generation (VICTORY_SL_ONE_TOKEN; \
             off: each asks with its own counter)"
        );
        on || ahead()
    })
}

/// `VICTORY_SL_TOKEN_AHEAD=1` ([`Ahead`]). Read once: one counter or two is
/// chosen for the run, and a switch between them would step the indices back.
pub(super) fn ahead() -> bool {
    static AHEAD: OnceLock<bool> = OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_SL_TOKEN_AHEAD").is_ok_and(|v| v.trim() == "1"))
}

static NEXT_INDEX: AtomicU32 = AtomicU32::new(1);

/// The next index of the one counter.
pub(super) fn next_index() -> u32 {
    NEXT_INDEX.fetch_add(1, Relaxed)
}

/// Tokens kept by upscaling id.
pub(super) struct Ring {
    ids: [AtomicU64; 32],
    tokens: [AtomicUsize; 32],
    indices: [AtomicU32; 32],
}

pub(super) static TOKENS: Ring = Ring::new();

impl Ring {
    pub(super) const fn new() -> Self {
        Ring {
            ids: [const { AtomicU64::new(0) }; 32],
            tokens: [const { AtomicUsize::new(0) }; 32],
            indices: [const { AtomicU32::new(0) }; 32],
        }
    }

    /// Upscaling `id`'s token and its index (from the thread that records it).
    pub(super) fn keep(&self, id: u64, token: usize, index: u32) {
        let i = (id % 32) as usize;
        // (Marked unknown while it changes, so a reader never pairs an id with
        // another's token.)
        self.ids[i].store(0, Release);
        self.tokens[i].store(token, Release);
        self.indices[i].store(index, Release);
        self.ids[i].store(id, Release);
    }

    /// Upscaling `id`'s token and index, if kept and not yet replaced (32
    /// upscalings on).
    pub(super) fn kept(&self, id: u64) -> Option<(usize, u32)> {
        if id == 0 {
            return None;
        }
        let i = (id % 32) as usize;
        if self.ids[i].load(Acquire) != id {
            return None;
        }
        let token = self.tokens[i].load(Acquire);
        let index = self.indices[i].load(Acquire);
        (self.ids[i].load(Acquire) == id && token != 0).then_some((token, index))
    }
}

/// Where a present's token comes from.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum TokenFrom {
    /// The scene's, kept by its upscaling (token, index).
    Scene(usize, u32),
    /// A new one, with this index (no scene, or none kept for it).
    New(u32),
}

/// Presents whose scene was not the one their token was chosen for (a scene
/// submitted between the two looks, as with `VICTORY_PRESENT_THREAD`).
pub(super) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

/// The present took scene `taken`; its token was chosen when the scene
/// looked at was `chosen` (`None`: none newer than the last presented):
/// whether they differ (then counted).
pub(super) fn mismatched(taken: Option<u64>, chosen: Option<u64>) -> bool {
    let differ = taken.is_some() && taken != chosen;
    if differ {
        MISMATCHED.fetch_add(1, Relaxed);
    }
    differ
}

/// A present about to take scene `scene` (`None`: none newer than the last
/// presented): its token.
pub(super) fn for_present(ring: &Ring, scene: Option<u64>, next: impl FnOnce() -> u32) -> TokenFrom {
    match scene.and_then(|id| ring.kept(id)) {
        Some((token, index)) => TokenFrom::Scene(token, index),
        None => TokenFrom::New(next()),
    }
}

/// `VICTORY_SL_TOKEN_AHEAD=1` (off by default): one token per title frame, as
/// `VICTORY_SL_ONE_TOKEN=1`, with each frame's SIMULATION_START set where two
/// counters set it: right after the present before returned, not at the
/// frame's own present.
///
/// All of it is kept in the calls lock (`Calls::ahead` in `streamline.rs`):
/// the record's choice of token, what a present's end starts or parks and the
/// present's choice are made under that one lock, so they cannot interleave.
/// (With atomics alone a record could take index p while a present's end
/// takes p + 1 and sends its SIMULATION_START before p's, which p's present
/// then sends late: out of index order.)
///
/// - A present's end ([`Ahead::after_present`]): if an upscaling newer than
///   the scene presented is recorded already, the newest one's kept token gets
///   its SIMULATION_START now and is marked started. The next present takes
///   the newest scene submitted, and with one present in the line (a title
///   present returns when the one before it has been sent) only the next
///   frame's upscalings can be recorded by then. Else a new index of the
///   counter is asked, its token gets SIMULATION_START and is parked.
/// - A record ([`Ahead::for_record`]): the parked token if there is one (its
///   SIMULATION_START is set, so it is marked started), else a new index.
///   Kept in [`TOKENS`] for the present, as with one token.
/// - A present ([`Ahead::for_present`]): its scene's kept token, else the
///   parked one (a present with no scene, or one whose scene's DLSS did not
///   run), else a new index. It sets SIMULATION_START itself only on a token
///   not started ahead ([`Ahead::presenting`], counted): a second upscaling
///   before one present (the first took the parked token), or a new index.
/// - A parked token nobody took is replaced at the next present's end
///   (counted), or left at the end of the run: Streamline then saw an index
///   with its SIMULATION_START alone, as two counters leave one at every
///   run's end.
/// - With `VICTORY_SL_ONE_TOKEN=1` too: this (the same wiring, with the marker
///   ahead).
pub(super) struct Ahead {
    /// The token parked at the last present's end (token, index), its
    /// SIMULATION_START set.
    parked: Option<(usize, u32)>,
    /// Kept tokens whose SIMULATION_START was set ahead, by upscaling id
    /// modulo 32 as in [`TOKENS`]: (id, index).
    started: [(u64, u32); 32],
    /// The newest upscaling id whose token is kept.
    newest: u64,
    /// The highest index a SIMULATION_START was set on.
    highest_start: u32,
    /// The index the last present carried (0: none yet).
    last_present: u32,
    /// The kept scene last started at a present's end (id, index).
    last_kept_started: Option<(u64, u32)>,
    pub(super) counts: Counts,
}

/// What [`Ahead`] did since the start, for the line at frame generation's
/// switch-on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Counts {
    /// Present ends that set SIMULATION_START on the newest kept scene's token.
    pub(super) started_kept: u64,
    /// Present ends whose newest kept scene had been started already (nothing
    /// set again; nothing parked).
    pub(super) kept_already_started: u64,
    /// Present ends that parked a new token.
    pub(super) parked: u64,
    /// Parked tokens taken by a record, and by a present.
    pub(super) to_records: u64,
    pub(super) to_presents: u64,
    /// Parked tokens replaced before anything took them.
    pub(super) dropped: u64,
    /// Presents that set their own SIMULATION_START (a token not started
    /// ahead: the fallback, with one token's timing).
    pub(super) at_present: u64,
    /// SIMULATION_STARTs set on an index below one set before.
    pub(super) out_of_order: u64,
    /// Presents whose index is not above the one before, and above it by more
    /// than one.
    pub(super) backward: u64,
    pub(super) skips: u64,
}

impl Counts {
    const ZERO: Counts = Counts {
        started_kept: 0,
        kept_already_started: 0,
        parked: 0,
        to_records: 0,
        to_presents: 0,
        dropped: 0,
        at_present: 0,
        out_of_order: 0,
        backward: 0,
        skips: 0,
    };
}

/// Where [`Ahead::for_present`] found a present's token.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Present {
    /// The scene's, kept by its upscaling; `started`: its SIMULATION_START is
    /// set.
    Scene { token: usize, index: u32, started: bool },
    /// The one parked at the end of the present before (started).
    Parked { token: usize, index: u32 },
    /// A new one, with this index (not started).
    New(u32),
}

/// What [`Ahead::after_present`] did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum After {
    /// SIMULATION_START on the newest kept scene's token.
    Kept,
    /// The newest kept scene's token was started already: nothing.
    AlreadyStarted,
    /// SIMULATION_START on a new index's token, parked.
    Parked,
    /// Streamline gave no token for the new index: nothing.
    NoToken,
}

fn slot(id: u64) -> usize {
    (id % 32) as usize
}

impl Default for Ahead {
    fn default() -> Self {
        Self::new()
    }
}

impl Ahead {
    pub(super) const fn new() -> Self {
        Ahead {
            parked: None,
            started: [(0, 0); 32],
            newest: 0,
            highest_start: 0,
            last_present: 0,
            last_kept_started: None,
            counts: Counts::ZERO,
        }
    }

    /// Upscaling `id`'s token at its record (the calls lock held): the parked
    /// one if there is one, else a new index of the counter (`next`) and its
    /// token (`fetch`). Kept in `ring` for the present that takes the scene.
    /// `None`: Streamline gave no token.
    pub(super) fn for_record(
        &mut self,
        ring: &Ring,
        id: u64,
        next: impl FnOnce() -> u32,
        fetch: impl FnOnce(u32) -> Option<usize>,
    ) -> Option<(usize, u32)> {
        let (token, index) = match self.parked.take() {
            Some((token, index)) => {
                self.counts.to_records += 1;
                self.started[slot(id)] = (id, index);
                (token, index)
            }
            None => {
                let index = next();
                (fetch(index)?, index)
            }
        };
        ring.keep(id, token, index);
        self.newest = self.newest.max(id);
        Some((token, index))
    }

    /// The token of a present about to take scene `scene` (`None`: none newer
    /// than the last presented), the calls lock held: the scene's kept one,
    /// else the parked one, else a new index of the counter (`next`; its token
    /// is the caller's to ask).
    pub(super) fn for_present(&mut self, ring: &Ring, scene: Option<u64>, next: impl FnOnce() -> u32) -> Present {
        if let Some(id) = scene
            && let Some((token, index)) = ring.kept(id)
        {
            return Present::Scene { token, index, started: self.is_started(id, index) };
        }
        if let Some((token, index)) = self.parked.take() {
            self.counts.to_presents += 1;
            return Present::Parked { token, index };
        }
        Present::New(next())
    }

    /// A present carries `index`, its SIMULATION_START set ahead (`started`)
    /// or not: whether the present sets it itself, now (counted), and its
    /// step from the present before (counted).
    pub(super) fn presenting(&mut self, index: u32, started: bool) -> bool {
        if !started {
            self.counts.at_present += 1;
            self.sent(index);
        }
        if self.last_present != 0 {
            if index <= self.last_present {
                self.counts.backward += 1;
            } else if index - self.last_present > 1 {
                self.counts.skips += 1;
            }
        }
        self.last_present = index;
        !started
    }

    /// Right after a present returned (the calls lock held; `presented`: the
    /// newest scene a present took): the next frame's SIMULATION_START, set by
    /// `start` on a token. On the newest scene recorded past `presented` if
    /// there is one (nothing if its token was started already); else on the
    /// token of a new index of the counter (`next`, `fetch`), then parked for
    /// the next record or present.
    pub(super) fn after_present(
        &mut self,
        ring: &Ring,
        presented: u64,
        next: impl FnOnce() -> u32,
        fetch: impl FnOnce(u32) -> Option<usize>,
        start: impl FnOnce(usize),
    ) -> After {
        let newest = self.newest;
        if newest > presented
            && let Some((token, index)) = ring.kept(newest)
        {
            if self.is_started(newest, index) {
                self.counts.kept_already_started += 1;
                return After::AlreadyStarted;
            }
            start(token);
            self.started[slot(newest)] = (newest, index);
            self.sent(index);
            self.counts.started_kept += 1;
            self.last_kept_started = Some((newest, index));
            return After::Kept;
        }
        let index = next();
        let Some(token) = fetch(index) else {
            return After::NoToken;
        };
        start(token);
        self.sent(index);
        if self.parked.replace((token, index)).is_some() {
            self.counts.dropped += 1;
        }
        self.counts.parked += 1;
        After::Parked
    }

    /// The index of the token parked now, if one is.
    pub(super) fn parked_index(&self) -> Option<u32> {
        self.parked.map(|(_, index)| index)
    }

    /// The kept scene last started at a present's end (id, index).
    pub(super) fn last_kept_started(&self) -> Option<(u64, u32)> {
        self.last_kept_started
    }

    fn is_started(&self, id: u64, index: u32) -> bool {
        self.started[slot(id)] == (id, index)
    }

    /// A SIMULATION_START was set on `index`.
    fn sent(&mut self, index: u32) {
        if index < self.highest_start {
            self.counts.out_of_order += 1;
        }
        self.highest_start = self.highest_start.max(index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_present_uses_the_token_its_scene_s_upscaling_kept() {
        let ring = Ring::new();
        ring.keep(7, 0x7000, 70);
        assert_eq!(for_present(&ring, Some(7), || unreachable!()), TokenFrom::Scene(0x7000, 70));
        // The same scene's token again (a present held off by the rescue, say).
        assert_eq!(for_present(&ring, Some(7), || unreachable!()), TokenFrom::Scene(0x7000, 70));
    }

    #[test]
    fn a_present_without_a_scene_or_without_a_kept_token_asks_a_new_index() {
        let ring = Ring::new();
        assert_eq!(for_present(&ring, None, || 41), TokenFrom::New(41));
        // Frame generation alone: the upscaling was noted, DLSS kept no token.
        assert_eq!(for_present(&ring, Some(8), || 42), TokenFrom::New(42));
    }

    #[test]
    fn a_token_replaced_32_upscalings_on_is_not_taken_for_an_older_id() {
        let ring = Ring::new();
        ring.keep(3, 0x3000, 30);
        ring.keep(35, 0x3500, 350);
        assert_eq!(ring.kept(3), None);
        assert_eq!(ring.kept(35), Some((0x3500, 350)));
        assert_eq!(ring.kept(0), None);
    }

    #[test]
    fn a_scene_other_than_the_token_s_is_counted() {
        let before = MISMATCHED.load(Relaxed);
        // Taken the scene the token was chosen for, or none at all: fine.
        assert!(!mismatched(Some(5), Some(5)));
        assert!(!mismatched(None, Some(5)));
        assert!(!mismatched(None, None));
        // A newer scene than the one looked at, or one where none was seen.
        assert!(mismatched(Some(6), Some(5)));
        assert!(mismatched(Some(5), None));
        assert!(MISMATCHED.load(Relaxed) >= before + 2);
    }

    #[test]
    fn the_index_only_grows() {
        let a = next_index();
        let b = next_index();
        assert!(b > a);
    }

    /// `VICTORY_SL_TOKEN_AHEAD`, without Streamline: a counter of its own,
    /// a token per index (0x1000 + index), and every SIMULATION_START and
    /// present written down in order.
    struct Bed {
        ring: Ring,
        ahead: Ahead,
        counter: u32,
        /// SIMULATION_STARTs: (index, where).
        starts: Vec<(u32, &'static str)>,
        /// Presents: (index, whether it set its own SIMULATION_START).
        presents: Vec<(u32, bool)>,
        /// The newest scene a present took.
        presented: u64,
    }

    fn token_of(index: u32) -> usize {
        0x1000 + index as usize
    }

    fn index_of(token: usize) -> u32 {
        (token - 0x1000) as u32
    }

    impl Bed {
        fn new() -> Self {
            Bed { ring: Ring::new(), ahead: Ahead::new(), counter: 1, starts: Vec::new(), presents: Vec::new(), presented: 0 }
        }

        fn next(counter: &mut u32) -> u32 {
            let index = *counter;
            *counter += 1;
            index
        }

        /// The record of upscaling `id`: the index it got.
        fn record(&mut self, id: u64) -> u32 {
            let counter = &mut self.counter;
            let (token, index) =
                self.ahead.for_record(&self.ring, id, || Bed::next(counter), |i| Some(token_of(i))).unwrap();
            assert_eq!(token, token_of(index));
            index
        }

        /// A present's end.
        fn end(&mut self) -> After {
            let counter = &mut self.counter;
            let starts = &mut self.starts;
            self.ahead.after_present(
                &self.ring,
                self.presented,
                || Bed::next(counter),
                |i| Some(token_of(i)),
                |token| starts.push((index_of(token), "after the present before")),
            )
        }

        /// A present taking scene `scene` (`None`: none new): where its token
        /// came from.
        fn present(&mut self, scene: Option<u64>) -> Present {
            let counter = &mut self.counter;
            let from = self.ahead.for_present(&self.ring, scene, || Bed::next(counter));
            let (index, started) = match from {
                Present::Scene { index, started, .. } => (index, started),
                Present::Parked { index, .. } => (index, true),
                Present::New(index) => (index, false),
            };
            let here = self.ahead.presenting(index, started);
            if here {
                self.starts.push((index, "at its present"));
            }
            self.presents.push((index, here));
            if let Some(id) = scene {
                self.presented = id;
            }
            from
        }

        fn start_indices(&self) -> Vec<u32> {
            self.starts.iter().map(|s| s.0).collect()
        }
    }

    /// The record of the next scene and the end of the present before race
    /// (the record usually runs a scene ahead): either way the scene's index
    /// gets its SIMULATION_START once, at that present's end, and its present
    /// sets none.
    #[test]
    fn record_first_and_present_end_first_both_start_the_scene_ahead() {
        // The record first: its index is kept, then started by the end.
        let mut bed = Bed::new();
        assert_eq!(bed.record(1), 1);
        assert_eq!(bed.end(), After::Kept);
        assert_eq!(bed.present(Some(1)), Present::Scene { token: token_of(1), index: 1, started: true });
        // The end first: a new index parked with its marker, which the record takes.
        let mut other = Bed::new();
        assert_eq!(other.end(), After::Parked);
        assert_eq!(other.ahead.parked_index(), Some(1));
        assert_eq!(other.record(1), 1);
        assert_eq!(other.present(Some(1)), Present::Scene { token: token_of(1), index: 1, started: true });
        for bed in [&bed, &other] {
            assert_eq!(bed.starts, vec![(1, "after the present before")]);
            assert_eq!(bed.presents, vec![(1, false)]);
            assert_eq!(bed.ahead.counts.at_present, 0);
        }
        assert_eq!(bed.ahead.counts.started_kept, 1);
        assert_eq!((other.ahead.counts.parked, other.ahead.counts.to_records), (1, 1));
    }

    /// Steady play, the two orders mixed: one index a frame, every marker in
    /// index order, before its present, none at a present.
    #[test]
    fn steady_play_starts_every_frame_ahead_in_order() {
        let mut bed = Bed::new();
        for id in 1..=12u64 {
            if id % 3 == 0 {
                bed.end();
                bed.record(id);
            } else {
                bed.record(id);
                bed.end();
            }
            bed.present(Some(id));
        }
        assert_eq!(bed.start_indices(), (1..=12).collect::<Vec<u32>>());
        assert!(bed.starts.iter().all(|s| s.1 == "after the present before"));
        assert_eq!(bed.presents.iter().map(|p| p.0).collect::<Vec<u32>>(), (1..=12).collect::<Vec<u32>>());
        let c = bed.ahead.counts;
        assert_eq!((c.at_present, c.out_of_order, c.backward, c.skips, c.dropped), (0, 0, 0, 0, 0));
        assert_eq!(c.started_kept + c.parked, 12);
        assert_eq!(c.to_records, c.parked);
    }

    /// Two upscalings before one present, the end of the present before
    /// first: the first takes the parked token, the second a new index; the
    /// present takes the second, which sets its own marker (the fallback),
    /// and the first index is never presented (a skip).
    #[test]
    fn two_upscalings_after_the_park_the_second_falls_back_at_its_present() {
        let mut bed = Bed::new();
        bed.record(1);
        bed.end();
        bed.present(Some(1));
        assert_eq!(bed.end(), After::Parked);
        assert_eq!(bed.record(2), 2);
        assert_eq!(bed.record(3), 3);
        assert_eq!(bed.present(Some(3)), Present::Scene { token: token_of(3), index: 3, started: false });
        assert_eq!(bed.starts, vec![(1, "after the present before"), (2, "after the present before"), (3, "at its present")]);
        let c = bed.ahead.counts;
        assert_eq!((c.at_present, c.skips, c.backward, c.out_of_order), (1, 1, 0, 0));
    }

    /// Two upscalings recorded before the end of the present before: the
    /// end starts the newest, which the present takes; the older index gets
    /// no marker and no present.
    #[test]
    fn two_upscalings_before_the_end_start_the_newest() {
        let mut bed = Bed::new();
        bed.record(1);
        bed.end();
        bed.present(Some(1));
        bed.record(2);
        bed.record(3);
        assert_eq!(bed.end(), After::Kept);
        assert_eq!(bed.ahead.last_kept_started(), Some((3, 3)));
        assert_eq!(bed.present(Some(3)), Present::Scene { token: token_of(3), index: 3, started: true });
        assert_eq!(bed.start_indices(), vec![1, 3]);
        let c = bed.ahead.counts;
        assert_eq!((c.at_present, c.skips, c.out_of_order), (0, 1, 0));
    }

    /// Presents with no scene (a load, a menu): each takes the token the end
    /// of the present before parked, with its marker set there; then the
    /// first record takes the last one parked.
    #[test]
    fn a_present_with_no_scene_takes_the_parked_token() {
        let mut bed = Bed::new();
        for expected in 1..=3u32 {
            assert_eq!(bed.end(), After::Parked);
            assert_eq!(bed.ahead.parked_index(), Some(expected));
            assert_eq!(bed.present(None), Present::Parked { token: token_of(expected), index: expected });
        }
        assert_eq!(bed.end(), After::Parked);
        assert_eq!(bed.record(1), 4);
        bed.present(Some(1));
        assert_eq!(bed.start_indices(), vec![1, 2, 3, 4]);
        assert!(bed.presents.iter().all(|p| !p.1));
        let c = bed.ahead.counts;
        assert_eq!((c.to_presents, c.to_records, c.at_present, c.dropped), (3, 1, 0, 0));
    }

    /// A parked token nothing takes (frame generation stopped presenting, or
    /// the run ends): the next end replaces it (counted) and its index is
    /// never used again; the record takes the newer one.
    #[test]
    fn a_parked_token_never_taken_is_replaced_and_dropped() {
        let mut bed = Bed::new();
        assert_eq!(bed.end(), After::Parked);
        assert_eq!(bed.ahead.parked_index(), Some(1));
        assert_eq!(bed.end(), After::Parked);
        assert_eq!(bed.ahead.counts.dropped, 1);
        assert_eq!(bed.ahead.parked_index(), Some(2));
        assert_eq!(bed.record(1), 2);
        assert_eq!(bed.ahead.parked_index(), None);
        bed.present(Some(1));
        assert_eq!(bed.presents, vec![(2, false)]);
        // Index 1 had its marker alone.
        assert_eq!(bed.start_indices(), vec![1, 2]);
    }

    /// A late scene: its upscaling took the parked token, but the present
    /// after it ran before the scene was submitted, so that present took a
    /// new index (the fallback). The next end finds the scene started already
    /// and sets nothing; its present carries a lower index (a backward step).
    #[test]
    fn a_late_scene_steps_the_index_back_and_is_counted() {
        let mut bed = Bed::new();
        bed.record(1);
        bed.end();
        bed.present(Some(1));
        assert_eq!(bed.end(), After::Parked);
        assert_eq!(bed.record(2), 2);
        assert_eq!(bed.present(None), Present::New(3));
        assert_eq!(bed.end(), After::AlreadyStarted);
        assert_eq!(bed.present(Some(2)), Present::Scene { token: token_of(2), index: 2, started: true });
        let c = bed.ahead.counts;
        assert_eq!((c.backward, c.at_present, c.kept_already_started), (1, 1, 1));
        // 3's marker came after 2's: in order.
        assert_eq!(c.out_of_order, 0);
    }

    /// A scene the end did not start while a newer one was (its present came
    /// before the newer scene was submitted): its marker at its present comes
    /// after the newer index's, counted as out of order.
    #[test]
    fn a_marker_below_one_already_set_is_counted_out_of_order() {
        let mut bed = Bed::new();
        bed.record(1);
        bed.end();
        bed.present(Some(1));
        bed.record(2);
        bed.record(3);
        assert_eq!(bed.end(), After::Kept);
        assert_eq!(bed.present(Some(2)), Present::Scene { token: token_of(2), index: 2, started: false });
        assert_eq!(bed.ahead.counts.out_of_order, 1);
        assert_eq!(bed.end(), After::AlreadyStarted);
        bed.present(Some(3));
        assert_eq!(bed.start_indices(), vec![1, 3, 2]);
        assert_eq!(bed.presents, vec![(1, false), (2, true), (3, false)]);
    }

    /// Streamline gave no token at a present's end: nothing set or parked;
    /// the next present asks its own and sets its marker.
    #[test]
    fn no_token_at_the_end_leaves_the_marker_to_the_present() {
        let mut bed = Bed::new();
        let after = bed.ahead.after_present(&bed.ring, 0, || 1, |_| None, |_| unreachable!());
        assert_eq!(after, After::NoToken);
        assert_eq!(bed.ahead.parked_index(), None);
        bed.counter = 2;
        assert_eq!(bed.present(None), Present::New(2));
        assert_eq!(bed.presents, vec![(2, true)]);
    }
}
