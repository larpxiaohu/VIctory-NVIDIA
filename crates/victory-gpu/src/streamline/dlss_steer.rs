//! `VICTORY_SL_DLSS_STEER=1` (off by default): two counters as without it,
//! with DLSS's frame index kept far from the slot of the present in flight.
//!
//! Streamline keeps a frame's data by its index modulo 32. With two counters
//! frame generation asks with the present number N and DLSS with the
//! upscaling's id. When the next scene's upscaling is recorded while a
//! present's tags are still needed and (N - that scene's DLSS index) is 0
//! modulo 32, the present's tags are gone ("Failed to find global tag"):
//! about one generated frame in 40 is then not shown, until frame generation
//! goes off and on again and the gap between the counters is drawn anew. (All
//! 15 faults of 1-2 Dec had that 0, and none of 95 clean switch-ons: about
//! one switch-on in 32 drew it.)
//!
//! With the switch DLSS asks with `id + offset`, an offset that only grows.
//! At each present that takes a scene (`present_begins`, on the presenting
//! thread, where the gap is exact) G = (N - (id + offset)) mod 32 for that
//! scene's id; if G is not the target, the offset grows by (G - target)
//! mod 32 (1 to 31) for the upscalings recorded from then on. G is measured
//! with the offset as it is now, so the scenes recorded before a move (one or
//! two) keep their place and cause no second move. The target G is 17: the
//! next scene's (N - its DLSS index) is then 16, half the ring from the
//! fault's 0, and the scenes recorded 1 to 3 ahead (where records run) sit at
//! 16, 15 and 14. A scene 17 ahead would meet N's slot; that is counted
//! (`Counts::far_ahead`).
//!
//! In steady play (one upscaling a present) the gap stays where it is, so the
//! offset moves only after a drift: a present with no scene (a menu, a load,
//! a movie) or an upscaling no present took. A move is a forward skip of 1 to
//! 31 in DLSS's own indices (its viewport only); frame generation's indices,
//! markers, tags and options are as without the switch. 2^32 is a multiple of
//! 32, so the 32-bit wrap of the indices moves no gap.
//!
//! Read at every present (`crate::asked_for!`; with `VICTORY_AB`, on and off
//! while the title runs: release builds have the A/B switches too). Off again,
//! the offset stays where it is (DLSS's index never steps back); only further
//! moves stop.
//!
//! The values one asks for are the fault's own quantity, the NEXT scene's
//! (N - its DLSS index) mod 32, 0 being the fault; the taken scene's G is one
//! more ([`taken_for`]):
//! - `VICTORY_SL_DLSS_STEER_TO=<0..31>`, diagnostics builds only: the steer's
//!   aim instead of 16. 0 puts the next scene's DLSS index in the slot of the
//!   present in flight on purpose (the old fault, every time).
//! - `VICTORY_SL_GAP_START=<0..31>`, every build (a test; off when unset): at
//!   each frame-generation switch-on, the offset moves forward once so that the
//!   upscalings recorded from then on are at this value ([`gap_start`]). 0
//!   forces the fault.

/// `VICTORY_SL_DLSS_STEER=1`.
pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_SL_DLSS_STEER")
}

/// Streamline's ring: a frame's data is kept by its index modulo this (the old
/// fault needs (N - the next scene's DLSS index) = 0 modulo 32).
const SLOTS: u32 = 32;

/// The next scene's gap the switch keeps: (N - the next scene's DLSS index)
/// mod 32, half the ring from the fault's 0.
pub(super) const NEXT_TARGET: u32 = 16;

/// The same aim as the taken scene's gap G: 17.
pub(super) const TARGET: u32 = taken_for(NEXT_TARGET);

/// The taken scene's gap G for a next scene's gap `next`: the next scene's
/// DLSS index is one higher, so G is `next` + 1, modulo 32.
pub(super) const fn taken_for(next: u32) -> u32 {
    (next % SLOTS + 1) % SLOTS
}

/// The next scene's gap for a taken scene's gap `taken`: `taken` - 1, modulo
/// 32.
pub(super) const fn next_for(taken: u32) -> u32 {
    (taken % SLOTS + SLOTS - 1) % SLOTS
}

/// The steer's target as the taken scene's G: [`TARGET`] (17); in a
/// diagnostics build `VICTORY_SL_DLSS_STEER_TO` (the next scene's gap, 0 to
/// 31) instead, read once.
pub(super) fn target() -> u32 {
    #[cfg(feature = "diagnostics")]
    {
        static TO: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *TO.get_or_init(|| {
            let asked = std::env::var("VICTORY_SL_DLSS_STEER_TO").ok();
            let to = target_for(asked.as_deref());
            if asked.is_some() {
                tracing::info!(
                    asked = asked.as_deref().unwrap_or(""),
                    next_target32 = next_for(to),
                    target_gap32 = to,
                    "VICTORY_SL_DLSS_STEER_TO (diagnostics build): the next scene's (present number - its DLSS index) \
                     mod 32 that VICTORY_SL_DLSS_STEER=1 aims at (0 to 31; anything else: 16), the taken scene's gap one \
                     more; 0 puts the next scene's DLSS index in the slot of the present in flight on purpose"
                );
            }
            to
        })
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        TARGET
    }
}

/// `VICTORY_SL_DLSS_STEER_TO`'s value as the taken scene's G: the next
/// scene's gap asked (0 to 31) plus one, else (or unset) [`TARGET`].
#[cfg(any(feature = "diagnostics", test))]
fn target_for(value: Option<&str>) -> u32 {
    parse_next(value).map_or(TARGET, taken_for)
}

/// `VICTORY_SL_GAP_START=<0..31>` (every build; off when unset or not 0 to
/// 31; read once): a test that forces the gap at each frame-generation
/// switch-on. The value is the next scene's (N - its DLSS index) mod 32. With
/// two counters the offset then moves forward once ([`Steer::force`]) so that
/// the scene that present takes is at the value + 1, and the upscalings
/// recorded from then on at the value. 0 is the old fault, at every switch-on
/// instead of one in 32. Without `VICTORY_SL_DLSS_STEER` it stays so (two
/// counters as before, the fault forced); with it, the next present steers the
/// gap back to the target. One token per frame has no gap: there it is ignored
/// (and said so).
pub(super) fn gap_start() -> Option<u32> {
    static GAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let asked = std::env::var("VICTORY_SL_GAP_START").ok();
        let gap = parse_next(asked.as_deref());
        if asked.is_some() && gap.is_none() {
            tracing::warn!(asked = asked.as_deref().unwrap_or(""), "VICTORY_SL_GAP_START is not 0 to 31: off");
        }
        gap
    })
}

/// A next scene's gap asked for (`VICTORY_SL_GAP_START`,
/// `VICTORY_SL_DLSS_STEER_TO`): 0 to 31, else (or unset) none.
fn parse_next(value: Option<&str>) -> Option<u32> {
    value.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&g| g < SLOTS)
}

/// How many scenes past the one a present takes a record has to be to meet
/// that present's slot, with the taken scene at gap `target`: a scene k past it
/// sits at `target` - k, so k = `target` (32 for a target of 0).
pub(super) fn far(target: u32) -> u64 {
    match target % SLOTS {
        0 => u64::from(SLOTS),
        t => u64::from(t),
    }
}

/// The gap between a present's index `present` and a DLSS index `dlss` in
/// Streamline's slots: (present - dlss) mod 32, with each index taken modulo
/// 32 as Streamline takes it (2^32 is a multiple of 32, so this is also their
/// 32-bit difference modulo 32).
pub(super) fn gap(present: u32, dlss: u32) -> u32 {
    (present % SLOTS + SLOTS - dlss % SLOTS) % SLOTS
}

/// The forward step of the offset that brings gap `gap` to `target`:
/// (gap - target) mod 32; 0 when they are equal, else 1 to 31.
pub(super) fn step(gap: u32, target: u32) -> u32 {
    (gap % SLOTS + SLOTS - target % SLOTS) % SLOTS
}

/// DLSS's index for upscaling `id` with `offset`: the id cut to 32 bits, as
/// without the switch, when the offset is 0.
pub(super) fn index(id: u64, offset: u64) -> u32 {
    id.wrapping_add(offset) as u32
}

/// What the switch keeps, in the calls lock (`Calls::steer` in
/// `streamline.rs`): the record reads the offset, the present moves it.
pub(super) struct Steer {
    /// Added to every upscaling's id for DLSS's index; only grows.
    offset: u64,
    /// The newest upscaling id DLSS recorded, and the index the last record
    /// asked with.
    newest: u64,
    last_index: u32,
    /// The present number of the last move, and its gap before and after.
    last_move_at: Option<u32>,
    last_move: Option<(u32, u32)>,
    pub(super) counts: Counts,
}

/// What [`Steer`] saw since the start, for the line at frame generation's
/// switch-on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Counts {
    /// Moves of the offset.
    pub(super) moves: u64,
    /// Moves at a present number that had made one already (none expected:
    /// one measure a present).
    pub(super) moves_same_present: u64,
    /// Presents that took their scene while an upscaling far enough past it to
    /// meet that present's slot ([`far`]: 17 at the target) was recorded
    /// already.
    pub(super) far_ahead: u64,
    /// The most upscalings recorded past the scene a present took.
    pub(super) most_ahead: u64,
    /// Switch-ons whose gap `VICTORY_SL_GAP_START` forced (not in `moves`).
    pub(super) forced: u64,
}

/// A move of the offset at a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    /// The taken scene's gap G before and after.
    pub(super) before: u32,
    pub(super) after: u32,
    /// The step, and the offset after it.
    pub(super) step: u32,
    pub(super) offset: u64,
}

impl Default for Steer {
    fn default() -> Self {
        Self::new()
    }
}

impl Steer {
    pub(super) const fn new() -> Self {
        Steer {
            offset: 0,
            newest: 0,
            last_index: 0,
            last_move_at: None,
            last_move: None,
            counts: Counts { moves: 0, moves_same_present: 0, far_ahead: 0, most_ahead: 0, forced: 0 },
        }
    }

    /// DLSS's index for upscaling `id`, at its record (two counters, the calls
    /// lock held).
    pub(super) fn index(&mut self, id: u64) -> u32 {
        let index = index(id, self.offset);
        self.newest = self.newest.max(id);
        self.last_index = index;
        index
    }

    /// With the switch on: present `present` takes the scene of upscaling `id`
    /// (the calls lock held). Counts how far the records run ahead of it, and
    /// moves the offset when the scene's gap G with the offset as it is now is
    /// not `target`; the move, if it made one.
    pub(super) fn at_present(&mut self, present: u32, id: u64, target: u32) -> Option<Move> {
        let ahead = self.newest.saturating_sub(id);
        self.counts.most_ahead = self.counts.most_ahead.max(ahead);
        if ahead >= far(target) {
            self.counts.far_ahead += 1;
        }
        let moved = self.move_to(present, id, target);
        if moved.step == 0 {
            return None;
        }
        self.counts.moves += 1;
        if self.last_move_at == Some(present) {
            self.counts.moves_same_present += 1;
        }
        self.last_move_at = Some(present);
        self.last_move = Some((moved.before, moved.after));
        Some(moved)
    }

    /// `VICTORY_SL_GAP_START`: at a frame-generation switch-on, present
    /// `present` takes the scene of upscaling `id` (the calls lock held). The
    /// offset moves forward once so that the scene's gap G, with the offset as
    /// it is now, is `taken` (a step of 0 if it is already); counted apart from
    /// the steer's moves.
    pub(super) fn force(&mut self, present: u32, id: u64, taken: u32) -> Move {
        self.counts.forced += 1;
        self.move_to(present, id, taken)
    }

    /// Moves the offset forward so that present `present` and the scene of
    /// upscaling `id` are `target` apart; the gap before and after.
    fn move_to(&mut self, present: u32, id: u64, target: u32) -> Move {
        let before = gap(present, index(id, self.offset));
        let step = step(before, target);
        self.offset += u64::from(step);
        let after = gap(present, index(id, self.offset));
        Move { before, after, step, offset: self.offset }
    }

    pub(super) fn offset(&self) -> u64 {
        self.offset
    }

    /// The index the last record asked with.
    pub(super) fn last_index(&self) -> u32 {
        self.last_index
    }

    /// The last move's gap before and after.
    pub(super) fn last_move(&self) -> Option<(u32, u32)> {
        self.last_move
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_step_brings_any_gap_to_the_target_forward() {
        for target in 0..SLOTS {
            for g in 0..SLOTS {
                let s = step(g, target);
                assert!(s < SLOTS);
                assert_eq!(s == 0, g == target, "gap {g}, target {target}");
                // The DLSS index grows by the step, so the gap falls by it.
                assert_eq!((g + SLOTS - s) % SLOTS, target, "gap {g}, target {target}");
            }
        }
        // Below the target the step wraps modulo 32 and is still forward.
        assert_eq!(step(0, 17), 15);
        assert_eq!(step(16, 17), 31);
        assert_eq!(step(18, 17), 1);
        assert_eq!(step(17, 1), 16);
        assert_eq!(step(0, 1), 31);
    }

    #[test]
    fn the_gap_takes_each_index_modulo_32_as_streamline_does() {
        assert_eq!(gap(40, 8), 0);
        assert_eq!(gap(3, 4), 31);
        assert_eq!(gap(4, 3), 1);
        // Across the 32-bit wrap: u32::MAX is 31 modulo 32, as -1 is.
        assert_eq!(u32::MAX % 32, 31);
        assert_eq!(gap(0, u32::MAX), 1);
        assert_eq!(gap(u32::MAX, 0), 31);
        assert_eq!(gap(30, u32::MAX - 1), 0);
        // So the 32-bit difference gives the same gap.
        for (a, b) in [(0u32, u32::MAX), (5, 4_000_000_000), (u32::MAX - 3, 9), (123_456, 123_456)] {
            assert_eq!(gap(a, b), a.wrapping_sub(b) % 32, "{a} - {b}");
        }
        // Without a move the index is the id cut to 32 bits, as without the switch.
        assert_eq!(index(7, 0), 7);
        assert_eq!(index(u64::from(u32::MAX) + 3, 0), 2);
        assert_eq!(index(u64::from(u32::MAX), 2), 1);
    }

    /// The values asked for (`VICTORY_SL_GAP_START`,
    /// `VICTORY_SL_DLSS_STEER_TO`) are the next scene's gap, 0 to 31; the
    /// taken scene's is one more.
    #[test]
    fn the_values_asked_are_the_next_scene_s_gap_0_to_31() {
        assert_eq!(parse_next(None), None);
        assert_eq!(parse_next(Some("0")), Some(0));
        assert_eq!(parse_next(Some(" 16 ")), Some(16));
        assert_eq!(parse_next(Some("31")), Some(31));
        assert_eq!(parse_next(Some("32")), None);
        assert_eq!(parse_next(Some("")), None);
        assert_eq!(parse_next(Some("-1")), None);
        assert_eq!(parse_next(Some("x")), None);
        assert_eq!((taken_for(0), taken_for(16), taken_for(31)), (1, 17, 0));
        for next in 0..SLOTS {
            assert_eq!(next_for(taken_for(next)), next);
        }
        assert_eq!((NEXT_TARGET, TARGET), (16, 17));
    }

    /// The steer's aim: the next scene at 16 (the taken one at 17) unless a
    /// valid next scene's gap is asked (`VICTORY_SL_DLSS_STEER_TO`, diagnostics
    /// builds).
    #[test]
    fn the_target_is_17_unless_a_valid_one_is_asked() {
        assert_eq!(target_for(None), 17);
        assert_eq!(target_for(Some("0")), 1);
        assert_eq!(target_for(Some(" 16 ")), 17);
        assert_eq!(target_for(Some("31")), 0);
        assert_eq!(target_for(Some("32")), 17);
        assert_eq!(target_for(Some("-1")), 17);
        assert_eq!(target_for(Some("x")), 17);
    }

    /// Steady play with records one scene ahead (a present takes scene k
    /// while k + 1 is recorded): one move at the first present, then none;
    /// every scene recorded after that move meets its present at the target,
    /// and the next scene, recorded meanwhile, at 16.
    #[test]
    fn steady_play_moves_once_and_then_holds_the_target() {
        let mut steer = Steer::new();
        let (mut present, mut id) = (100u32, 10u64);
        let mut indices = std::collections::HashMap::new();
        indices.insert(id, steer.index(id));
        let mut moves = Vec::new();
        for _ in 0..60 {
            indices.insert(id + 1, steer.index(id + 1));
            moves.extend(steer.at_present(present, id, TARGET));
            if id >= 12 {
                assert_eq!(gap(present, indices[&id]), TARGET, "present {present}, scene {id}");
                assert_eq!(gap(present, indices[&(id + 1)]), NEXT_TARGET, "present {present}, scene {}", id + 1);
            }
            present += 1;
            id += 1;
        }
        // (100 - 10) mod 32 = 26: one step of 9.
        assert_eq!(moves, vec![Move { before: 26, after: 17, step: 9, offset: 9 }]);
        assert_eq!(steer.counts.moves_same_present, 0);
        assert_eq!(steer.counts.far_ahead, 0);
        assert_eq!(steer.counts.most_ahead, 1);
    }

    /// The two drifts, each followed by steady play: a present with no scene
    /// (the gap grows by 1) and an upscaling no present took (it falls by 1).
    /// One move after each, forward, and the target again.
    #[test]
    fn a_drift_makes_one_move_and_the_offset_only_grows() {
        let mut steer = Steer::new();
        let (mut present, mut id) = (7u32, 1u64);
        steer.index(id);
        let mut offsets = vec![steer.offset()];
        let mut moves_per_stretch = Vec::new();
        for drift in ["none", "a present with no scene", "an upscaling never presented", "a present with no scene"] {
            match drift {
                "a present with no scene" => present += 1,
                "an upscaling never presented" => {
                    id += 1;
                    steer.index(id);
                }
                _ => {}
            }
            let before = steer.counts.moves;
            for _ in 0..20 {
                steer.index(id + 1);
                steer.at_present(present, id, TARGET);
                assert_eq!(gap(present, index(id, steer.offset())), TARGET);
                offsets.push(steer.offset());
                present += 1;
                id += 1;
            }
            moves_per_stretch.push(steer.counts.moves - before);
        }
        // (7 - 1) mod 32 = 6 at the start: one move; then one after each drift.
        assert_eq!(moves_per_stretch, vec![1, 1, 1, 1]);
        assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(steer.counts.moves_same_present, 0);
    }

    /// Records three scenes ahead and a drift: one move, and none for the
    /// scenes recorded before it with the old offset (G is measured with the
    /// offset as it is now), so no churn.
    #[test]
    fn scenes_recorded_before_a_move_cause_no_second_move() {
        let mut steer = Steer::new();
        let (mut present, mut id) = (1000u32, 300u64);
        for k in 0..3 {
            steer.index(id + k);
        }
        let play = |steer: &mut Steer, present: &mut u32, id: &mut u64| {
            for _ in 0..10 {
                steer.index(*id + 3);
                steer.at_present(*present, *id, TARGET);
                *present += 1;
                *id += 1;
            }
        };
        play(&mut steer, &mut present, &mut id);
        assert_eq!(steer.counts.moves, 1);
        // A present with no scene: the gap drifts by one.
        present += 1;
        play(&mut steer, &mut present, &mut id);
        assert_eq!(steer.counts.moves, 2);
        assert_eq!((steer.counts.most_ahead, steer.counts.far_ahead), (3, 0));
    }

    /// The offset only grows whatever the presents and upscalings do (a
    /// pseudo-random run of both drifts), and each present ends at the
    /// target.
    #[test]
    fn the_offset_never_falls() {
        let mut steer = Steer::new();
        let (mut present, mut id) = (1u32, 1u64);
        let mut seed = 0x2545_f491_u32;
        let mut last = 0;
        for _ in 0..2000 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            match seed >> 28 {
                0 => present += 1,
                1 => {
                    id += 1;
                    steer.index(id);
                }
                _ => {}
            }
            steer.index(id + 1);
            steer.at_present(present, id, TARGET);
            assert!(steer.offset() >= last);
            assert_eq!(gap(present, index(id, steer.offset())), TARGET);
            last = steer.offset();
            present += 1;
            id += 1;
        }
        assert_eq!(steer.counts.moves_same_present, 0);
    }

    /// At the target the scenes recorded 1 to 3 ahead sit at 16, 15 and 14,
    /// at least 13 slots from N - 1, N and N + 1; with the next scene asked at
    /// 0 (`VICTORY_SL_DLSS_STEER_TO=0`) its index is in N's slot.
    #[test]
    fn the_target_keeps_the_next_scenes_far_from_the_presents_slots() {
        for (target, clear) in [(TARGET, true), (taken_for(0), false)] {
            let mut steer = Steer::new();
            let (present, id) = (1000u32, 400u64);
            steer.index(id);
            steer.at_present(present, id, target);
            let ahead: Vec<u32> = (1..=3).map(|j| steer.index(id + j)).collect();
            if clear {
                assert_eq!(ahead.iter().map(|&dlss| gap(present, dlss)).collect::<Vec<u32>>(), vec![16, 15, 14]);
                for slot in [present - 1, present, present + 1] {
                    for &dlss in &ahead {
                        let g = gap(slot, dlss);
                        assert!(g.min(SLOTS - g) >= 13, "slot {slot}, index {dlss}: {g}");
                    }
                }
            } else {
                // The next scene (one ahead) in the present's own slot.
                assert_eq!(gap(present, ahead[0]), 0);
            }
        }
    }

    /// A present that takes its scene with a record far enough past it to meet
    /// its slot (17 at the target) already made is counted.
    #[test]
    fn records_far_enough_ahead_to_meet_the_present_s_slot_are_counted() {
        assert_eq!((far(TARGET), far(taken_for(0)), far(0)), (17, 1, 32));
        let mut steer = Steer::new();
        steer.index(10);
        steer.index(26);
        steer.at_present(50, 10, TARGET);
        assert_eq!((steer.counts.far_ahead, steer.counts.most_ahead), (0, 16));
        steer.index(28);
        steer.at_present(51, 11, TARGET);
        assert_eq!((steer.counts.far_ahead, steer.counts.most_ahead), (1, 17));
    }

    /// Two moves at one present number are counted (the presenting thread
    /// measures once a present, so this stays 0 in a run).
    #[test]
    fn a_second_move_at_the_same_present_is_counted() {
        let mut steer = Steer::new();
        assert!(steer.at_present(100, 10, TARGET).is_some());
        assert!(steer.at_present(100, 12, TARGET).is_some());
        assert_eq!(steer.counts.moves_same_present, 1);
        assert!(steer.at_present(101, 12, TARGET).is_some());
        assert_eq!(steer.counts.moves_same_present, 1);
    }

    /// Across the 32-bit wrap of DLSS's index the slots run on (2^32 is a
    /// multiple of 32): no drift, no move after the first.
    #[test]
    fn the_wrap_of_the_index_is_no_drift() {
        let mut steer = Steer::new();
        let mut present = 77u32;
        let mut id = u64::from(u32::MAX) - 12;
        steer.index(id);
        let mut last = 0;
        for _ in 0..30 {
            steer.index(id + 1);
            steer.at_present(present, id, TARGET);
            assert_eq!(gap(present, index(id, steer.offset())), TARGET);
            assert!(steer.offset() >= last);
            last = steer.offset();
            present += 1;
            id += 1;
        }
        assert!(index(id, steer.offset()) < 100, "the index wrapped");
        assert_eq!(steer.counts.moves, 1);
    }

    /// `VICTORY_SL_GAP_START`: from any gap the switch-on's scene ends one
    /// above the next scene's gap asked, by one forward step, counted apart
    /// from the steer's moves.
    #[test]
    fn a_forced_gap_is_reached_from_any_gap_by_one_forward_step() {
        for next in 0..SLOTS {
            for start in 0..u64::from(SLOTS) {
                let mut steer = Steer::new();
                // Present 640 (0 modulo 32) takes scene 640 - start: gap `start`.
                let id = 640 - start;
                let forced = steer.force(640, id, taken_for(next));
                assert_eq!(forced.before, start as u32);
                assert_eq!(forced.after, taken_for(next));
                assert_eq!(next_for(forced.after), next);
                // The next scene, recorded after the force.
                assert_eq!(gap(640, steer.index(id + 1)), next);
                assert!(forced.step < SLOTS);
                assert_eq!(steer.offset(), u64::from(forced.step));
                assert_eq!((steer.counts.forced, steer.counts.moves), (1, 0));
            }
        }
    }

    /// The forced fault and its cure as a run sees them (records one scene
    /// ahead: the next scene is recorded while the present before it is in
    /// flight). `VICTORY_SL_GAP_START=0` at the switch-on puts every next
    /// scene's DLSS index in that present's slot; without the steer it stays
    /// so through steady play, with it the next present moves the gap back to
    /// the target and only the scene recorded at the switch-on's present shares
    /// a slot.
    #[test]
    fn gap_start_0_forces_the_shared_slot_until_the_steer_moves_it() {
        for steer_on in [false, true] {
            let mut steer = Steer::new();
            let (mut present, mut id) = (500u32, 77u64);
            steer.index(id);
            // The switch-on: present 500 takes scene 77.
            assert_eq!(steer.force(present, id, taken_for(0)).after, 1);
            let mut shared = Vec::new();
            for _ in 0..20 {
                let next = steer.index(id + 1);
                shared.push(gap(present, next) == 0);
                present += 1;
                id += 1;
                if steer_on {
                    steer.at_present(present, id, TARGET);
                }
            }
            if steer_on {
                assert!(shared[0]);
                assert!(shared[1..].iter().all(|s| !s));
                assert_eq!(steer.counts.moves, 1);
            } else {
                assert!(shared.iter().all(|&s| s));
            }
            // The offset only grew.
            assert!(steer.offset() > 0);
        }
    }
}
