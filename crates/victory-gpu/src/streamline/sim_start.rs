//! Where a frame's first latency marker, SIMULATION_START, is set; and
//! `VICTORY_SL_SIM_AT_PRESENT=1` (off by default).
//!
//! With two counters (frame generation asks Streamline with the present
//! number, DLSS with the upscaling's id) the next frame's SIMULATION_START is
//! set right after a present returns (`present_ends`), on the next present
//! number: Streamline sees the time the presenting thread then spends on the
//! frame as its simulation. With one token (`VICTORY_SL_ONE_TOKEN=1`) a
//! frame's token is only known at its own present, so its SIMULATION_START is
//! set there, microseconds before SIMULATION_END.
//!
//! `VICTORY_SL_SIM_AT_PRESENT=1`: two counters as without it, with only that
//! marker moved to where one token puts it. `present_ends` asks no token for
//! the next frame and sets no marker on it; `present_begins` then sets
//! SIMULATION_START itself, since no simulation was marked for its frame.
//! The indices, constants, tags and options stay as they are: it tells
//! whether the moment of that marker alone makes the difference one token
//! makes.
//!
//! Read at every present end (`crate::asked_for!`; with `VICTORY_AB` in a
//! diagnostics build, on and off while the title runs). Each frame still gets
//! exactly one SIMULATION_START: after the present before if that end had the
//! switch off, else at its own present.

use std::sync::atomic::AtomicU64;

/// `VICTORY_SL_SIM_AT_PRESENT=1`.
pub(super) fn at_present() -> bool {
    crate::asked_for!("VICTORY_SL_SIM_AT_PRESENT")
}

/// Where the next frame's SIMULATION_START goes, as decided at a present's
/// end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Next {
    /// Now, right after this present returned, on the next present number
    /// (two counters).
    AfterThisPresent,
    /// At the next frame's own present (one token; two counters with
    /// `VICTORY_SL_SIM_AT_PRESENT=1`).
    AtItsPresent,
    /// Now, right after this present returned, on the token the next frame
    /// will use (one token with `VICTORY_SL_TOKEN_AHEAD=1`: the newest scene's
    /// kept token, or a new one parked; `one_token::Ahead`).
    Ahead,
}

/// `one_token`: one token per frame is on; `ahead`:
/// `VICTORY_SL_TOKEN_AHEAD=1` (which uses one token); `at_present`:
/// `VICTORY_SL_SIM_AT_PRESENT=1` (for two counters only).
pub(super) fn next(one_token: bool, ahead: bool, at_present: bool) -> Next {
    if ahead {
        Next::Ahead
    } else if one_token || at_present {
        Next::AtItsPresent
    } else {
        Next::AfterThisPresent
    }
}

/// Presents with two counters that set their own SIMULATION_START (every one
/// with the switch on; without it only where the end of the present before
/// set none), since the start. For the line at frame generation's switch-on.
pub(super) static MARKED_AT_PRESENT: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_counters_mark_the_next_frame_after_this_present() {
        assert_eq!(next(false, false, false), Next::AfterThisPresent);
    }

    #[test]
    fn the_switch_moves_the_marker_to_the_frame_s_own_present() {
        assert_eq!(next(false, false, true), Next::AtItsPresent);
    }

    #[test]
    fn one_token_marks_at_the_present_with_or_without_the_switch() {
        assert_eq!(next(true, false, false), Next::AtItsPresent);
        assert_eq!(next(true, false, true), Next::AtItsPresent);
    }

    /// `VICTORY_SL_TOKEN_AHEAD=1` (one token, so `one_token` is on with it):
    /// after this present, on the next frame's own token, whatever
    /// `VICTORY_SL_SIM_AT_PRESENT` says.
    #[test]
    fn token_ahead_marks_after_this_present_on_the_next_frame_s_token() {
        assert_eq!(next(true, true, false), Next::Ahead);
        assert_eq!(next(true, true, true), Next::Ahead);
    }

    /// Flipped while the title runs (`VICTORY_AB`), each frame gets one
    /// SIMULATION_START: the end of the present before marks it (and says so)
    /// or the frame's own present does, never both, never neither.
    #[test]
    fn a_flip_between_presents_marks_every_frame_once() {
        // (What `present_ends` and `present_begins` do with `simulating`.)
        let mut simulating: Option<u32> = None;
        let mut marks = Vec::new();
        for (frame, on) in (1u32..).zip([false, true, true, false, false, true, false]) {
            // present_begins(frame)
            if simulating != Some(frame) {
                marks.push((frame, "at its present"));
            }
            simulating = None;
            // present_ends(frame), with the switch as it is now
            if next(false, false, on) == Next::AfterThisPresent {
                marks.push((frame + 1, "after the present before"));
                simulating = Some(frame + 1);
            }
        }
        let frames: Vec<u32> = marks.iter().map(|m| m.0).collect();
        // Frames 1..=7 each once, in order (8 is marked after 7 returned).
        assert_eq!(frames, (1..=8).collect::<Vec<u32>>());
        // Where: after a present ended with the switch off, at the present otherwise.
        assert_eq!(marks[1], (2, "after the present before"));
        assert_eq!(marks[2], (3, "at its present"));
        assert_eq!(marks[3], (4, "at its present"));
        assert_eq!(marks[4], (5, "after the present before"));
        assert_eq!(marks[6], (7, "at its present"));
    }
}
