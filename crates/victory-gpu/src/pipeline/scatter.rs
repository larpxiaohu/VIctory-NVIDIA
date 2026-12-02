//! The title's heat-haze and in-scattering pass under water only
//! (`VICTORY_SCATTER_UNDER_WATER=1`).
//!
//! The launchers leave that pass (compute program [`SCATTER`]) out through
//! `VICTORY_LEAVE_OUT`: above water it adds only some distance haze and costs
//! card time, but under water it is what lights the water's volume, and
//! without it the picture there was almost black (the owner's eye and
//! recordings, 2026-12-02). The title switches to its under-water view with
//! the under-water picture's program ([`UNDER_WATER`], compute too): its
//! first dispatch came exactly when the camera went under water.
//!
//! With the switch on and [`SCATTER`] named in `VICTORY_LEAVE_OUT`, the
//! pass's pipelines are made as any other (not left out at creation, and
//! started at once so they are there when the player dives), and each of
//! their dispatches runs only while [`UNDER_WATER`] was dispatched in the
//! title's current frame or one of the [`WINDOW`] before (which of the two
//! comes first in a frame is not known): at most one frame late going in,
//! [`WINDOW`] frames of tail coming out. Above water such a dispatch is left
//! out as the pipeline was before. Not named (the F1 menu's "RUN"): the pass
//! runs always, nothing here acts; switch off: left out always, as before.
//!
//! Each pipeline's role is decided once, when the title creates it ([`role`],
//! kept on `make::Pending`); a dispatch reads it before the host pipeline is
//! looked up, so above water the pass's pipeline is neither made nor waited for
//! on the title's thread (it is made by the workers from its creation on,
//! `make::early`), and only integers are compared.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Shader;

/// The heat-haze and in-scattering pass (`victory_shader::emit`).
pub(crate) const SCATTER: &str = "731a39171b568298";
/// The under-water picture's program (`victory_shader::emit`).
pub(crate) const UNDER_WATER: &str = "926c46bab3b86bd6";
/// Title frames after the last under-water dispatch in which the pass still runs.
const WINDOW: u64 = 3;

/// What a pipeline is to this gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Role {
    /// Nothing (and every pipeline while the gate is off).
    #[default]
    None,
    /// The in-scattering pass: runs only under water.
    Scatter,
    /// The under-water picture: its dispatches say the camera is under water.
    UnderWater,
}

/// `VICTORY_SCATTER_UNDER_WATER=1` (anything else, or unset: off).
fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("VICTORY_SCATTER_UNDER_WATER").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the gate acts: the switch is on and [`SCATTER`] is named in
/// `VICTORY_LEAVE_OUT`. Read once; says so in the log once.
pub(crate) fn gated() -> bool {
    static GATED: OnceLock<bool> = OnceLock::new();
    *GATED.get_or_init(|| {
        if !asked() {
            return false;
        }
        let named = super::make::named_to_leave_out(SCATTER);
        if named {
            tracing::info!(
                "VICTORY_SCATTER_UNDER_WATER=1: the in-scattering pass {SCATTER} (named in VICTORY_LEAVE_OUT) is made and runs \
                 only while the under-water picture's program {UNDER_WATER} ran in the title's frame or the {WINDOW} before; \
                 above water it is left out as before"
            );
        } else {
            tracing::info!(
                "VICTORY_SCATTER_UNDER_WATER=1: the in-scattering pass {SCATTER} is not named in VICTORY_LEAVE_OUT, so it runs \
                 always and the switch does nothing"
            );
        }
        named
    })
}

/// The role of a pipeline made of `shaders` (decided once, when the title creates it).
pub(crate) fn role(shaders: &[Arc<Shader>]) -> Role {
    if !gated() {
        return Role::None;
    }
    role_of(shaders.iter().map(|s| s.hash.as_str()))
}

/// [`SCATTER`] before [`UNDER_WATER`]: a pipeline holding both (none can: both
/// are compute programs, one to a pipeline) is gated and says nothing.
fn role_of<'a>(mut hashes: impl Iterator<Item = &'a str> + Clone) -> Role {
    if hashes.clone().any(|h| h == SCATTER) {
        Role::Scatter
    } else if hashes.any(|h| h == UNDER_WATER) {
        Role::UnderWater
    } else {
        Role::None
    }
}

/// The title frame ([`crate::queue::frame_count`]) of the last under-water
/// dispatch, plus one; 0: none yet.
static LAST_UNDER: AtomicU64 = AtomicU64::new(0);
/// The pass's dispatches run and left out since the last [`line`].
static RAN: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether the pass runs in title frame `now`, the last under-water dispatch
/// having been in frame `last` (`None`: never). A `last` ahead of `now` (a
/// thread that read the frame before another stored it) counts as now.
fn runs(now: u64, last: Option<u64>) -> bool {
    last.is_some_and(|at| now.saturating_sub(at) <= WINDOW)
}

/// At a draw or dispatch of a pipeline of `role`: whether it goes to the card.
/// [`Role::None`]: always, and nothing is touched.
pub(crate) fn goes(role: Role) -> bool {
    match role {
        Role::None => true,
        role => goes_at(role, crate::queue::frame_count()),
    }
}

/// [`goes`] in title frame `now`.
fn goes_at(role: Role, now: u64) -> bool {
    match role {
        Role::None => true,
        Role::UnderWater => {
            LAST_UNDER.fetch_max(now.wrapping_add(1), Ordering::Relaxed);
            true
        }
        Role::Scatter => {
            let last = LAST_UNDER.load(Ordering::Relaxed).checked_sub(1);
            let run = runs(now, last);
            if run {
                RAN.fetch_add(1, Ordering::Relaxed);
            } else {
                LEFT.fetch_add(1, Ordering::Relaxed);
                super::make::note_left_out();
            }
            run
        }
    }
}

/// One line at most every 5 s, while the pass was asked for since the last
/// (called with the frame-rate line).
pub(crate) fn line() {
    if !gated() {
        return;
    }
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|then| now.duration_since(then) < std::time::Duration::from_secs(5)) {
        return;
    }
    let (ran, left) = (RAN.swap(0, Ordering::Relaxed), LEFT.swap(0, Ordering::Relaxed));
    *last = Some(now);
    drop(last);
    if ran == 0 && left == 0 {
        return;
    }
    let under = match LAST_UNDER.load(Ordering::Relaxed).checked_sub(1) {
        Some(at) => format!("frame {at}"),
        None => "never".to_owned(),
    };
    tracing::info!(
        "in-scattering pass under water only (VICTORY_SCATTER_UNDER_WATER=1), since the last line: {ran} dispatches ran, \
         {left} left out; the under-water picture last ran in {under}, now frame {}",
        crate::queue::frame_count()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_under_water_leaves_it_out() {
        assert!(!runs(0, None));
        assert!(!runs(12_345, None));
    }

    #[test]
    fn the_same_frame_and_up_to_three_after_run() {
        assert!(runs(100, Some(100)));
        assert!(runs(101, Some(100)));
        assert!(runs(103, Some(100)));
        assert!(!runs(104, Some(100)));
        assert!(!runs(5_000, Some(100)));
    }

    #[test]
    fn a_counter_from_zero_and_a_last_frame_ahead() {
        // Frame 0 is a frame (stored as 1, `None` is 0).
        assert!(runs(0, Some(0)));
        assert!(runs(3, Some(0)));
        assert!(!runs(4, Some(0)));
        // Stored by another thread after this one read the frame.
        assert!(runs(7, Some(8)));
        assert!(runs(0, Some(u64::MAX)));
        // At the counter's end.
        assert!(runs(u64::MAX, Some(u64::MAX - 3)));
        assert!(!runs(u64::MAX, Some(u64::MAX - 4)));
    }

    /// The only test that touches `LAST_UNDER`, `RAN` and `LEFT`.
    #[test]
    fn goes_follows_the_under_water_program() {
        let counts = || (RAN.load(Ordering::Relaxed), LEFT.load(Ordering::Relaxed));
        let (ran, left) = counts();
        // Never under water: left out, and counted.
        assert!(!goes_at(Role::Scatter, 1_000));
        assert_eq!(counts(), (ran, left + 1));
        // Neither role: goes, and nothing is stored or counted.
        assert!(goes(Role::None));
        assert!(goes_at(Role::None, 1_000));
        assert_eq!((LAST_UNDER.load(Ordering::Relaxed), counts()), (0, (ran, left + 1)));
        // The under-water picture in frame 1,000.
        assert!(goes_at(Role::UnderWater, 1_000));
        assert_eq!(LAST_UNDER.load(Ordering::Relaxed), 1_001);
        assert!(goes_at(Role::Scatter, 1_000));
        assert!(goes_at(Role::Scatter, 1_003));
        assert!(!goes_at(Role::Scatter, 1_004));
        assert_eq!(counts(), (ran + 2, left + 2));
        // A store of an earlier frame (another thread) does not move it back.
        assert!(goes_at(Role::UnderWater, 999));
        assert_eq!(LAST_UNDER.load(Ordering::Relaxed), 1_001);
        // Back under water at 2,000: runs again.
        assert!(goes_at(Role::UnderWater, 2_000));
        assert!(goes_at(Role::Scatter, 2_001));
        assert_eq!(counts(), (ran + 3, left + 2));
    }

    #[test]
    fn roles_by_hash() {
        assert_eq!(role_of([SCATTER].into_iter()), Role::Scatter);
        assert_eq!(role_of([UNDER_WATER].into_iter()), Role::UnderWater);
        assert_eq!(role_of(["02384a60fda6f2d0"].into_iter()), Role::None);
        assert_eq!(role_of(std::iter::empty()), Role::None);
        // Both (none can): gated, never the sign of water.
        assert_eq!(role_of([UNDER_WATER, SCATTER].into_iter()), Role::Scatter);
    }
}
