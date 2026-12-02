//! Frame generation's rescue: frame generation switched off for a moment and
//! on again when its presents keep showing one frame instead of two.
//!
//! Some runs enter a mode at a switch-on of frame generation (after loading or
//! after a movie) in which Streamline now and then finds no depth or motion
//! vector tag at its present ("[getTaggedResource] Failed to find global tag
//! kBufferTypeDepth / kBufferTypeMotionVectors", then "Couldn't lock the mutex
//! on sync present - will skip the present"): that present shows the rendered
//! frame and not the generated one. It lasts until frame generation is switched
//! off; an off of some time ends it (seen in the logs, also on old code). One
//! present off did not (a v1.8 check, 1 Dec 12:22); about 2 s off did (12:22:44).
//!
//! What is counted: a present after which `slDLSSGGetState` (asked after every
//! present with frame generation on already) says fewer frames were shown than
//! asked, while Streamline reported a missing tag less than a second before.
//! One-frame presents alone do not tell the mode from other runs: frame
//! generation shows one frame for whole stretches in runs without it (its own
//! pacing at low frame rates, the first presents after a switch-on). Over 379
//! logs of 29 Nov - 1 Dec: runs without the mode had at most 2 such presents
//! in the whole run; every run with it had at least 4 within 60 s.
//!
//! `VICTORY_FG_RESCUE=1`: [`COUNT`] of them within [`WINDOW_MS`] start a
//! rescue cycle, at most one every [`EVERY_MS`]. Attempt 1 keeps frame
//! generation off for [`OFF_FIRST_MS`] (the presents go on, as in a load). If Streamline reports a missing tag again within
//! [`WATCH_MS`] of its switch-on, attempt 2 keeps it off for [`OFF_SECOND_MS`].
//! Then the cycle ends, whatever follows (a line says whether the mode came
//! back). The off is the one a stretch without upscalings (a load) gives, the
//! off seen to end the mode twice (12:22:44, 13:39:03): the first held present
//! clears the tags (null tags) and switches off, the others set no constants
//! and no tags; the scene upscaled meanwhile is marked presented but not
//! tagged, so frame generation comes on only with a scene upscaled after the
//! last held present. An off with the
//! scene tagged at every present (v1.8.1's first cycle) did not end it, at
//! 0.5 s nor at 2 s (13:38:58, 13:38:59).
//! The rescue only ever holds frame generation off for a time: a movie,
//! a menu or a resize during the off keeps it off as always, and it comes on
//! again at the first present with an upscaling after both are over.
//!
//! To test at will, counted from the first present with frame generation on
//! (the world): `VICTORY_FG_RESCUE_AT=<seconds>` forces one attempt 1 (0.5 s
//! off, followed as above), `VICTORY_FG_RESCUE_AT_LONG=<seconds>` one 2 s off
//! (attempt 2 alone). Both off by default in the exe; the launchers set
//! `VICTORY_FG_RESCUE=1` since v1.7.2 (`VICTORY_FG_RESCUE=0` turns it off).
//!
//! Its log lines (all info, "frame generation rescue: ..."): the switches at
//! the start; "attempt N of 2: frame generation off for S s" with the reason
//! (`why`), frame, and the count that started it; "attempt N's off is over
//! after S s"; "the mode came back S s after attempt N's switch-on" (then
//! attempt 2, or "no more attempts in this cycle"); "the mode did not come
//! back within 10 s of attempt N's switch-on".

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One-frame presents with a missing tag that start a rescue cycle...
pub(super) const COUNT: usize = 4;
/// ...within this many milliseconds.
pub(super) const WINDOW_MS: u64 = 60_000;
/// At most one cycle in this many milliseconds (from cycle start to start).
pub(super) const EVERY_MS: u64 = 30_000;
/// How old Streamline's missing-tag report may be for a one-frame present to
/// count (it comes in the same present, or the one before).
pub(super) const TAG_AGE_MS: u64 = 1_000;
/// Attempt 1's off.
pub(super) const OFF_FIRST_MS: u64 = 500;
/// Attempt 2's off (about the off seen to end the mode, 2.07 s).
pub(super) const OFF_SECOND_MS: u64 = 2_000;
/// After an attempt's switch-on: a missing-tag report this soon says the mode
/// came back.
pub(super) const WATCH_MS: u64 = 10_000;

/// The switches: the automatic rescue, and the forced ones' times.
pub(super) struct Switches {
    pub(super) on: bool,
    pub(super) at_ms: Option<u64>,
    pub(super) at_long_ms: Option<u64>,
}

impl Switches {
    pub(super) fn any(&self) -> bool {
        self.on || self.at_ms.is_some() || self.at_long_ms.is_some()
    }
}

fn seconds_env(name: &str) -> Option<u64> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map(|s| (s * 1000.0) as u64)
}

pub(super) fn switches() -> &'static Switches {
    static SWITCHES: OnceLock<Switches> = OnceLock::new();
    SWITCHES.get_or_init(|| {
        let on = std::env::var("VICTORY_FG_RESCUE").is_ok_and(|v| v.trim() == "1");
        let at_ms = seconds_env("VICTORY_FG_RESCUE_AT");
        let at_long_ms = seconds_env("VICTORY_FG_RESCUE_AT_LONG");
        let s = |ms: Option<u64>| ms.map(|ms| ms as f64 / 1000.0);
        tracing::info!(
            on,
            at_s = s(at_ms),
            at_long_s = s(at_long_ms),
            count = COUNT,
            window_s = WINDOW_MS / 1000,
            every_s = EVERY_MS / 1000,
            first_off_s = OFF_FIRST_MS as f64 / 1000.0,
            second_off_s = OFF_SECOND_MS as f64 / 1000.0,
            watch_s = WATCH_MS / 1000,
            "frame generation rescue: off for a moment and on again when presents keep showing one frame with a missing \
             tag (VICTORY_FG_RESCUE); forced after the world: 0.5 s (VICTORY_FG_RESCUE_AT), 2 s (VICTORY_FG_RESCUE_AT_LONG)"
        );
        Switches { on, at_ms, at_long_ms }
    })
}

/// Streamline's missing-tag reports so far, and when the last one came.
static TAG_MISSES: AtomicU64 = AtomicU64::new(0);
static TAG_MISSED_MS: AtomicU64 = AtomicU64::new(0);

/// From Streamline's log callback: an error line. Atomics only (any thread).
pub(super) fn streamline_error(text: &str) {
    if switches().any() && text.contains("Failed to find global tag") {
        TAG_MISSED_MS.store(crate::host::now_ms(), Relaxed);
        TAG_MISSES.fetch_add(1, Relaxed);
    }
}

/// Why an attempt began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Why {
    /// `count` one-frame presents with a missing tag in `span_ms`.
    Kept { count: usize, span_ms: u64 },
    /// The mode came back `after_ms` after attempt 1's switch-on.
    CameBack { after_ms: u64 },
    /// `VICTORY_FG_RESCUE_AT` / `_AT_LONG`, this long after the world.
    Forced { after_ms: u64 },
}

/// Where a cycle is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Phase {
    /// No cycle: one-frame presents with a missing tag are counted.
    #[default]
    Idle,
    /// Frame generation held off until `until_ms` (attempt 1 or 2).
    Off { attempt: u8, began_ms: u64, until_ms: u64 },
    /// The off is over; frame generation comes on at the next present with an
    /// upscaling (or later, after a movie).
    Back { attempt: u8 },
    /// On again since `on_ms`: does the mode come back?
    Watch { attempt: u8, on_ms: u64 },
}

/// What a step did, for its line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Began { attempt: u8, off_ms: u64, why: Why },
    OffOver { attempt: u8, held_ms: u64 },
    CameBack { attempt: u8, after_ms: u64 },
    StayedAway { attempt: u8 },
}

/// The rescue's state; lives in the presents' own state (`Calls`), under the
/// lock the present path already holds.
#[derive(Default)]
pub(super) struct Rescue {
    /// When the counted one-frame presents came, since the last switch.
    seen: Vec<u64>,
    /// The missing-tag reports already counted.
    tags_taken: u64,
    /// The last present that showed fewer frames than asked, not counted yet.
    short_ms: Option<u64>,
    /// When the last cycle began.
    cycle_ms: Option<u64>,
    world_ms: Option<u64>,
    forced_done: bool,
    forced_long_done: bool,
    pub(super) phase: Phase,
}

impl Rescue {
    pub(super) const fn new() -> Self {
        Rescue {
            seen: Vec::new(),
            tags_taken: 0,
            short_ms: None,
            cycle_ms: None,
            world_ms: None,
            forced_done: false,
            forced_long_done: false,
            phase: Phase::Idle,
        }
    }

    /// Frame generation was switched (on or off): a new cycle of frame
    /// generation, nothing counted; switched on at `now()` after an
    /// attempt's off, the watch begins.
    pub(super) fn switched(&mut self, on: bool, now: impl FnOnce() -> u64) {
        self.seen.clear();
        self.short_ms = None;
        if on && let Phase::Back { attempt } = self.phase {
            self.phase = Phase::Watch { attempt, on_ms: now() };
        }
    }

    fn begin(&mut self, now_ms: u64, attempt: u8, why: Why) -> Step {
        let off_ms = if attempt == 1 { OFF_FIRST_MS } else { OFF_SECOND_MS };
        if attempt == 1 || matches!(why, Why::Forced { .. }) {
            self.cycle_ms = Some(now_ms);
        }
        self.seen.clear();
        self.short_ms = None;
        self.phase = Phase::Off { attempt, began_ms: now_ms, until_ms: now_ms + off_ms };
        Step::Began { attempt, off_ms, why }
    }

    /// At a present, before frame generation is decided: whether the rescue
    /// holds it off now. An off that is over moves on (`OffOver`).
    pub(super) fn hold(&mut self, now_ms: u64) -> (bool, Option<Step>) {
        let Phase::Off { attempt, began_ms, until_ms } = self.phase else {
            return (false, None);
        };
        if now_ms < until_ms {
            return (true, None);
        }
        self.phase = Phase::Back { attempt };
        (false, Some(Step::OffOver { attempt, held_ms: now_ms - began_ms }))
    }

    /// After a present with frame generation on: `short` when it showed fewer
    /// frames than asked; `tag_missed` when Streamline reported a missing tag
    /// not counted yet, at most [`TAG_AGE_MS`] old. A cycle begins when
    /// [`COUNT`] came within [`WINDOW_MS`] and none began in [`EVERY_MS`].
    pub(super) fn note(&mut self, now_ms: u64, short: bool, tag_missed: bool) -> Option<Step> {
        if !(short && tag_missed) || self.phase != Phase::Idle {
            return None;
        }
        self.seen.push(now_ms);
        self.seen.retain(|&t| now_ms.saturating_sub(t) < WINDOW_MS);
        if self.seen.len() < COUNT || self.cycle_ms.is_some_and(|c| now_ms.saturating_sub(c) < EVERY_MS) {
            return None;
        }
        let why = Why::Kept { count: self.seen.len(), span_ms: now_ms.saturating_sub(self.seen[0]) };
        Some(self.begin(now_ms, 1, why))
    }

    /// After every present with frame generation on: the forced attempts,
    /// each once, `at_ms` (attempt 1) and `at_long_ms` (a 2 s off) after the
    /// first such present. Not while an attempt's off is under way.
    pub(super) fn forced(&mut self, now_ms: u64, at_ms: Option<u64>, at_long_ms: Option<u64>) -> Option<Step> {
        let world = *self.world_ms.get_or_insert(now_ms);
        if matches!(self.phase, Phase::Off { .. } | Phase::Back { .. }) {
            return None;
        }
        let after_ms = now_ms.saturating_sub(world);
        let due = |at: Option<u64>, done: bool| !done && at.is_some_and(|at| after_ms >= at);
        if due(at_ms, self.forced_done) {
            self.forced_done = true;
            return Some(self.begin(now_ms, 1, Why::Forced { after_ms }));
        }
        if due(at_long_ms, self.forced_long_done) {
            self.forced_long_done = true;
            return Some(self.begin(now_ms, 2, Why::Forced { after_ms }));
        }
        None
    }

    /// After a present with frame generation on, while an attempt is watched:
    /// a missing-tag report at `missed_ms` (0: none yet) after its switch-on
    /// and within [`WATCH_MS`] says the mode came back (after attempt 1:
    /// attempt 2 begins); [`WATCH_MS`] without one ends the cycle.
    pub(super) fn watch(&mut self, now_ms: u64, missed_ms: u64) -> Vec<Step> {
        let (attempt, on_ms) = match self.phase {
            Phase::Watch { attempt, on_ms } => (attempt, on_ms),
            // On without a switch (the off was not taken): the watch begins now.
            Phase::Back { attempt } => {
                self.phase = Phase::Watch { attempt, on_ms: now_ms };
                return Vec::new();
            }
            _ => return Vec::new(),
        };
        if missed_ms >= on_ms && missed_ms > 0 && missed_ms - on_ms <= WATCH_MS {
            let after_ms = missed_ms - on_ms;
            let came = Step::CameBack { attempt, after_ms };
            if attempt == 1 {
                return vec![came, self.begin(now_ms, 2, Why::CameBack { after_ms })];
            }
            self.phase = Phase::Idle;
            return vec![came];
        }
        if now_ms.saturating_sub(on_ms) > WATCH_MS {
            self.phase = Phase::Idle;
            return vec![Step::StayedAway { attempt }];
        }
        Vec::new()
    }

    /// Streamline's report may come on its own thread just before or just
    /// after the state is read: a short present and a report not counted
    /// yet (`misses` so far, the last at `missed_ms`), both at most
    /// [`TAG_AGE_MS`] old, make one; each is counted once.
    pub(super) fn paired(&mut self, now_ms: u64, short_now: bool, misses: u64, missed_ms: u64) -> (bool, bool) {
        if short_now {
            self.short_ms = Some(now_ms);
        }
        let short = self.short_ms.is_some_and(|s| now_ms.saturating_sub(s) <= TAG_AGE_MS);
        let tag_missed = misses != self.tags_taken && now_ms.saturating_sub(missed_ms) <= TAG_AGE_MS;
        if short && tag_missed {
            self.tags_taken = misses;
            self.short_ms = None;
        }
        (short, tag_missed)
    }

    /// From `present_begins`: whether frame generation is held off for this
    /// present. Nothing but a field read unless an attempt's off is under way.
    pub(super) fn holding(&mut self, frame: u32) -> bool {
        if !matches!(self.phase, Phase::Off { .. }) {
            return false;
        }
        let (held, step) = self.hold(crate::host::now_ms());
        if let Some(step) = step {
            say(frame, step);
        }
        held
    }

    /// From `present_begins`, at a switch of frame generation.
    pub(super) fn switched_now(&mut self, on: bool) {
        self.switched(on, crate::host::now_ms);
    }

    /// After a present with frame generation on whose state was read
    /// (`shown` frames of `asked`): the cycle's next step, if any, and its
    /// line. The switches themselves are at the next presents.
    pub(super) fn after_present(&mut self, frame: u32, shown: u32, asked: u32) {
        let switches = switches();
        if !switches.any() {
            return;
        }
        let now = crate::host::now_ms();
        let mut steps: Vec<Step> = self.forced(now, switches.at_ms, switches.at_long_ms).into_iter().collect();
        if steps.is_empty() {
            steps = self.watch(now, TAG_MISSED_MS.load(Relaxed));
        }
        if steps.is_empty() && switches.on && self.phase == Phase::Idle {
            let (short, tag_missed) =
                self.paired(now, shown < asked, TAG_MISSES.load(Relaxed), TAG_MISSED_MS.load(Relaxed));
            steps.extend(self.note(now, short, tag_missed));
        }
        for step in steps {
            say(frame, step);
        }
    }
}

fn say(frame: u32, step: Step) {
    let s = |ms: u64| ms as f64 / 1000.0;
    match step {
        Step::Began { attempt, off_ms, why } => {
            let (why, count, seconds) = match why {
                Why::Kept { count, span_ms } => ("presents kept showing one frame with a missing tag", count, s(span_ms)),
                Why::CameBack { after_ms } => ("the mode came back after attempt 1", 0, s(after_ms)),
                Why::Forced { after_ms } => ("forced after the world (VICTORY_FG_RESCUE_AT / _AT_LONG)", 0, s(after_ms)),
            };
            tracing::info!(
                frame,
                attempt,
                off_s = s(off_ms),
                why,
                one_frame_presents = count,
                seconds,
                "frame generation rescue: attempt {attempt} of 2: frame generation off for {} s, then on again",
                s(off_ms)
            );
        }
        Step::OffOver { attempt, held_ms } => tracing::info!(
            frame,
            attempt,
            held_s = s(held_ms),
            "frame generation rescue: attempt {attempt}'s off is over; on again at the next present with an upscaling \
             (a movie or a menu keeps it off as always)"
        ),
        Step::CameBack { attempt, after_ms } => tracing::info!(
            frame,
            attempt,
            seconds = s(after_ms),
            "frame generation rescue: the mode came back after attempt {attempt}'s switch-on; {}",
            if attempt == 1 { "attempt 2 follows" } else { "no more attempts in this cycle (the next no sooner than 30 s after its start)" }
        ),
        Step::StayedAway { attempt } => tracing::info!(
            frame,
            attempt,
            "frame generation rescue: the mode did not come back within 10 s of attempt {attempt}'s switch-on; the cycle is over"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(r: &mut Rescue, from: u64) -> Option<Step> {
        for t in [from, from + 1_000, from + 2_000] {
            assert_eq!(r.note(t, true, true), None, "at {t}");
        }
        r.note(from + 3_000, true, true)
    }

    /// The off runs out at `at` and frame generation comes on there.
    fn back_on(r: &mut Rescue, at: u64) {
        assert!(matches!(r.hold(at), (false, Some(Step::OffOver { .. }))));
        r.switched(true, || at);
    }

    #[test]
    fn four_within_the_window_begin_attempt_1_of_half_a_second() {
        let mut r = Rescue::new();
        let step = kept(&mut r, 1_000);
        assert_eq!(
            step,
            Some(Step::Began { attempt: 1, off_ms: 500, why: Why::Kept { count: 4, span_ms: 3_000 } })
        );
        assert_eq!(r.phase, Phase::Off { attempt: 1, began_ms: 4_000, until_ms: 4_500 });
    }

    #[test]
    fn the_off_holds_for_its_time_then_moves_on() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        // Began at 3 s: held through 3.499 s.
        for t in [3_000, 3_016, 3_499] {
            assert_eq!(r.hold(t), (true, None), "at {t}");
        }
        assert_eq!(r.hold(3_500), (false, Some(Step::OffOver { attempt: 1, held_ms: 500 })));
        assert_eq!(r.phase, Phase::Back { attempt: 1 });
        // Not held again.
        assert_eq!(r.hold(3_516), (false, None));
    }

    #[test]
    fn a_short_present_without_a_missing_tag_or_a_tag_without_a_short_present_is_not_counted() {
        let mut r = Rescue::new();
        for i in 0..100 {
            assert_eq!(r.note(i * 100, true, false), None);
            assert_eq!(r.note(i * 100 + 50, false, true), None);
        }
        assert_eq!(r.phase, Phase::Idle);
    }

    #[test]
    fn older_than_the_window_falls_out() {
        let mut r = Rescue::new();
        for t in [0, 1_000, 2_000] {
            assert_eq!(r.note(t, true, true), None);
        }
        assert_eq!(r.note(61_000, true, true), None);
        assert_eq!(r.seen.len(), 2);
        assert_eq!(r.note(62_000, true, true), None);
        assert_eq!(r.seen.len(), 2);
        assert_eq!(r.note(63_000, true, true), None);
        assert!(matches!(r.note(64_000, true, true), Some(Step::Began { attempt: 1, .. })));
    }

    #[test]
    fn the_mode_back_within_10_s_brings_attempt_2_of_2_s() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        back_on(&mut r, 3_500);
        assert_eq!(r.phase, Phase::Watch { attempt: 1, on_ms: 3_500 });
        // An old report (before the switch-on) is not the mode coming back.
        assert_eq!(r.watch(4_000, 2_900), vec![]);
        // One 6 s after the switch-on.
        assert_eq!(
            r.watch(9_520, 9_500),
            vec![
                Step::CameBack { attempt: 1, after_ms: 6_000 },
                Step::Began { attempt: 2, off_ms: 2_000, why: Why::CameBack { after_ms: 6_000 } },
            ]
        );
        assert_eq!(r.phase, Phase::Off { attempt: 2, began_ms: 9_520, until_ms: 11_520 });
        assert_eq!(r.hold(11_519), (true, None));
        back_on(&mut r, 11_520);
        // After attempt 2: the mode back again ends the cycle, no attempt 3.
        assert_eq!(r.watch(12_000, 11_900), vec![Step::CameBack { attempt: 2, after_ms: 380 }]);
        assert_eq!(r.phase, Phase::Idle);
    }

    #[test]
    fn ten_quiet_seconds_end_the_cycle() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        back_on(&mut r, 3_500);
        assert_eq!(r.watch(13_500, 0), vec![]);
        assert_eq!(r.watch(13_501, 0), vec![Step::StayedAway { attempt: 1 }]);
        assert_eq!(r.phase, Phase::Idle);
        // A report later than the watch: not the mode coming back of this cycle.
        assert_eq!(r.watch(14_000, 13_900), vec![]);
    }

    #[test]
    fn at_most_one_cycle_every_30_seconds() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        back_on(&mut r, 3_500);
        r.watch(14_000, 0);
        assert_eq!(r.phase, Phase::Idle);
        // Four more from 15 s: too soon after the cycle's start at 3 s.
        for t in [15_000, 16_000, 17_000, 18_000, 32_999] {
            assert_eq!(r.note(t, true, true), None, "at {t}");
        }
        assert!(matches!(r.note(33_000, true, true), Some(Step::Began { attempt: 1, .. })));
    }

    #[test]
    fn nothing_is_counted_while_a_cycle_is_under_way() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        back_on(&mut r, 3_500);
        for t in [40_000, 41_000, 42_000, 43_000] {
            assert_eq!(r.note(t, true, true), None);
        }
        assert!(r.seen.is_empty());
    }

    #[test]
    fn frame_generation_on_without_a_switch_starts_the_watch() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        r.hold(3_500);
        assert_eq!(r.watch(3_600, 0), vec![]);
        assert_eq!(r.phase, Phase::Watch { attempt: 1, on_ms: 3_600 });
    }

    #[test]
    fn a_switch_off_during_the_off_changes_nothing_and_a_switch_on_only_after_it() {
        let mut r = Rescue::new();
        kept(&mut r, 0);
        // The rescue's own off, a movie's, a resize's: still held to its time.
        r.switched(false, || unreachable!());
        r.switched(true, || unreachable!());
        assert_eq!(r.hold(3_200), (true, None));
        // A movie still playing when the off is over: the watch begins at the real switch-on.
        r.hold(3_500);
        r.switched(false, || unreachable!());
        assert_eq!(r.phase, Phase::Back { attempt: 1 });
        r.switched(true, || 9_000);
        assert_eq!(r.phase, Phase::Watch { attempt: 1, on_ms: 9_000 });
    }

    #[test]
    fn a_short_present_and_a_report_pair_in_either_order_and_once() {
        let mut r = Rescue::new();
        assert_eq!(r.paired(1_000, false, 2, 990), (false, true));
        assert_eq!(r.paired(1_016, true, 2, 990), (true, true));
        assert_eq!(r.paired(1_032, true, 2, 990), (true, false));
        let mut r = Rescue::new();
        assert_eq!(r.paired(5_000, true, 0, 0), (true, false));
        assert_eq!(r.paired(5_016, false, 2, 5_010), (true, true));
        assert_eq!(r.paired(5_032, false, 4, 5_030), (false, true));
        let mut r = Rescue::new();
        assert_eq!(r.paired(10_000, true, 0, 0), (true, false));
        assert_eq!(r.paired(11_001, false, 2, 11_000), (false, true));
        assert_eq!(r.paired(13_000, true, 2, 11_000), (true, false));
    }

    #[test]
    fn a_switch_starts_the_count_again() {
        let mut r = Rescue::new();
        for t in [0, 1_000, 2_000] {
            r.note(t, true, true);
        }
        r.switched(true, || 0);
        assert_eq!(r.note(3_000, true, true), None);
        assert_eq!(r.seen.len(), 1);
    }

    #[test]
    fn the_forced_attempt_1_comes_once_at_its_time_after_the_world() {
        let mut r = Rescue::new();
        assert_eq!(r.forced(5_000, Some(20_000), None), None);
        assert_eq!(r.forced(24_999, Some(20_000), None), None);
        assert_eq!(
            r.forced(25_000, Some(20_000), None),
            Some(Step::Began { attempt: 1, off_ms: 500, why: Why::Forced { after_ms: 20_000 } })
        );
        back_on(&mut r, 25_500);
        r.watch(36_000, 0);
        assert_eq!(r.forced(90_000, Some(20_000), None), None);
        assert_eq!(r.phase, Phase::Idle);
    }

    #[test]
    fn the_forced_long_off_is_2_seconds_and_both_can_come() {
        let mut r = Rescue::new();
        r.forced(0, None, None);
        assert_eq!(
            r.forced(30_000, Some(20_000), Some(30_000)),
            Some(Step::Began { attempt: 1, off_ms: 500, why: Why::Forced { after_ms: 30_000 } })
        );
        // Not while the first one's off is under way...
        assert_eq!(r.forced(30_100, Some(20_000), Some(30_000)), None);
        back_on(&mut r, 30_500);
        // ...then the long one, a cycle of its own (attempt 2 alone).
        assert_eq!(
            r.forced(31_000, Some(20_000), Some(30_000)),
            Some(Step::Began { attempt: 2, off_ms: 2_000, why: Why::Forced { after_ms: 31_000 } })
        );
        back_on(&mut r, 33_000);
        assert_eq!(r.watch(43_001, 0), vec![Step::StayedAway { attempt: 2 }]);
        assert_eq!(r.forced(50_000, Some(20_000), Some(30_000)), None);
    }

    #[test]
    fn without_the_forced_switches_nothing_is_forced() {
        let mut r = Rescue::new();
        for t in [0, 100_000, 1_000_000] {
            assert_eq!(r.forced(t, None, None), None);
        }
        assert_eq!(r.phase, Phase::Idle);
    }

    #[test]
    fn a_forced_cycle_counts_for_the_30_second_limit() {
        let mut r = Rescue::new();
        r.forced(0, Some(0), None);
        back_on(&mut r, 500);
        r.watch(11_000, 0);
        assert_eq!(kept(&mut r, 20_000), None);
        assert!(matches!(r.note(30_000, true, true), Some(Step::Began { attempt: 1, .. })));
    }
}
