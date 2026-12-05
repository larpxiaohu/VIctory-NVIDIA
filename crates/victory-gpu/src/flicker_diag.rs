//! Off-by-default black-flickering fixes and per-frame spike diagnostics.
//!
//! Switches (all OFF when unset so unset matches `rel/v2.2-tester` exactly):
//! - `VICTORY_STATE_SYNC_FIX=1`: epoch-validate `draw::State`'s cached render-target
//!   and depth-stencil state against `HostList::transition` so intervening `ensure_state`
//!   calls (`State::ambient`, `readable`, `writable`, `before_shown_target`, copies/clears)
//!   never leave a target or DSV in the wrong host D3D12 state on the next draw.
//! - `VICTORY_PLACED_WAIT=1` (or `refuse`): wait narrowly for in-flight GPU submissions
//!   writing a `Step::Placed` copy's source or destination when `VICTORY_CARD_STEPS=2`
//!   handles a submission (`PLACED_SOURCE` / `PLACED_READER`; hand-ported from FoxHound
//!   `001958d`, `40c316d`, `9e0ed15`).
//! - `VICTORY_DESC_PAGE_BOUNDARY=1`: emit whole-record dirty parts in `descriptor::sync_heaps`
//!   so descriptor records straddling a 4 KiB watch-page boundary are mirrored when only the
//!   second page is dirtied (hand-ported from FoxHound #504 / Darner `7a2c516`).
//! - `VICTORY_TEX_SLOT_SAFE=1`: (a) requeue deferred `SHOW_AFTER` texture-slot flips whose
//!   memory is momentarily unmapped instead of dropping them forever (FoxHound `771655c` +
//!   `1d3c8d7`), and (b) keep `REPLACED` texture copies in `resource::let_go_idle` until no
//!   descriptor slot still references them (Darner `3b2560f`).
//! - `VICTORY_FLICKER_DIAG=1`: count and log per-frame spikes in unintended dropped draws,
//!   pending PSOs, stale RT/DSV barrier skips, `Step::Placed` hazards, descriptor page-boundary
//!   straddles, unmapped flip drops, and still-referenced replaced texture copies.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Parses a boolean `=1` switch (unset or anything other than `"1"` is `false`).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// Parses a flicker-fix switch that stays OFF when unset on non-RT runs
/// (`hw_rt == false`, preserving `rel/v2.2-tester` verbatim unless `=1`),
/// while defaulting ON under `VICTORY_HW_RT=1` (`hw_rt == true`) unless
/// explicitly rolled back with `=0`.
#[inline]
pub(crate) fn parse_rt_default_flag(value: Option<&str>, hw_rt: bool) -> bool {
    match value.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        Some(_) => false,
        None => hw_rt,
    }
}

/// `VICTORY_FLICKER_DIAG=1` (off by default).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_flag(std::env::var("VICTORY_FLICKER_DIAG").ok().as_deref()))
}

/// `VICTORY_STATE_SYNC_FIX` (OFF when unset on non-RT; ON by default under
/// `VICTORY_HW_RT=1` unless `=0`).
#[inline]
pub(crate) fn state_sync_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_rt_default_flag(
            std::env::var("VICTORY_STATE_SYNC_FIX").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// `VICTORY_DESC_PAGE_BOUNDARY` (OFF when unset on non-RT; ON by default under
/// `VICTORY_HW_RT=1` unless `=0`).
#[inline]
pub(crate) fn desc_page_boundary() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_rt_default_flag(
            std::env::var("VICTORY_DESC_PAGE_BOUNDARY").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// `VICTORY_TEX_SLOT_SAFE` (OFF when unset on non-RT; ON by default under
/// `VICTORY_HW_RT=1` unless `=0`).
#[inline]
pub(crate) fn tex_slot_safe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_rt_default_flag(
            std::env::var("VICTORY_TEX_SLOT_SAFE").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// Interval counters (swapped on each 5-second log line).
static STALE_RT: AtomicU64 = AtomicU64::new(0);
static STALE_DSV: AtomicU64 = AtomicU64::new(0);
static PLACED_SRC: AtomicU64 = AtomicU64::new(0);
static PLACED_RDR: AtomicU64 = AtomicU64::new(0);
static DESC_STRADDLE: AtomicU64 = AtomicU64::new(0);
static FLIP_UNMAPPED: AtomicU64 = AtomicU64::new(0);
static REPLACED_HELD: AtomicU64 = AtomicU64::new(0);

/// Per-frame drop spike tracker (used only when `VICTORY_FLICKER_DIAG=1`).
static PREV_DROPPED: AtomicU64 = AtomicU64::new(0);
static MAX_FRAME_DROPS: AtomicU64 = AtomicU64::new(0);
static MAX_MAKING: AtomicU64 = AtomicU64::new(0);
static SPIKE_LINES_LOGGED: AtomicU64 = AtomicU64::new(0);
static SPIKE_WINDOW_FRAMES: AtomicU64 = AtomicU64::new(0);
static SPIKE_BASELINE_SUM: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_stale_rt() {
    STALE_RT.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_stale_dsv() {
    STALE_DSV.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_placed_source() {
    PLACED_SRC.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_placed_reader() {
    PLACED_RDR.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_desc_straddle(count: u64) {
    if count > 0 {
        DESC_STRADDLE.fetch_add(count, Relaxed);
    }
}

#[inline]
pub(crate) fn note_flip_unmapped() {
    FLIP_UNMAPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_replaced_held() {
    REPLACED_HELD.fetch_add(1, Relaxed);
}

/// Pure spike predicate for per-frame dropped-draw monitoring.
/// Returns `true` when `frame_drops` spikes well above the rolling average
/// (`>= 16` above mean and `>= 2x` mean) or when pending PSO builds (`making`)
/// are non-zero alongside dropped draws.
pub(crate) fn is_drop_spike(frame_drops: u64, making: u64, avg_drops: u64) -> bool {
    if making > 0 && frame_drops > 0 {
        return true;
    }
    frame_drops >= avg_drops.saturating_add(16) && frame_drops >= avg_drops.saturating_mul(2)
}

/// Called once per presented frame from `Host::present` (`host.rs`).
/// No-op when `VICTORY_FLICKER_DIAG` is unset.
pub(crate) fn on_frame(frame: u64, dropped_since_log: u64, making: u64) {
    if !on() {
        return;
    }
    let prev = PREV_DROPPED.swap(dropped_since_log, Relaxed);
    let delta = dropped_since_log.saturating_sub(prev);
    let making_u64 = making;
    MAX_FRAME_DROPS.fetch_max(delta, Relaxed);
    MAX_MAKING.fetch_max(making_u64, Relaxed);

    let wf = SPIKE_WINDOW_FRAMES.fetch_add(1, Relaxed);
    let sum = SPIKE_BASELINE_SUM.fetch_add(delta, Relaxed);
    let avg = if wf >= 8 { sum / wf } else { u64::MAX / 4 };
    if wf >= 8 && is_drop_spike(delta, making_u64, avg) {
        let n = SPIKE_LINES_LOGGED.fetch_add(1, Relaxed);
        if n < 24 {
            tracing::warn!(
                frame,
                frame_drops = delta,
                avg_drops = avg,
                making = making_u64,
                stale_rt = STALE_RT.load(Relaxed),
                stale_dsv = STALE_DSV.load(Relaxed),
                "flicker diag spike (VICTORY_FLICKER_DIAG=1): dropped draws or pending pipelines spiked"
            );
        }
    }
}

/// Logs the 5-second diagnostic summary when `VICTORY_FLICKER_DIAG=1` is active.
pub(crate) fn log_interval(frames: f64, dropped_per_frame: f64, left_out_per_frame: f64) {
    if !on() {
        return;
    }
    let stale_rt = STALE_RT.swap(0, Relaxed);
    let stale_dsv = STALE_DSV.swap(0, Relaxed);
    let placed_src = PLACED_SRC.swap(0, Relaxed);
    let placed_rdr = PLACED_RDR.swap(0, Relaxed);
    let desc_straddle = DESC_STRADDLE.swap(0, Relaxed);
    let flip_unmapped = FLIP_UNMAPPED.swap(0, Relaxed);
    let replaced_held = REPLACED_HELD.swap(0, Relaxed);
    let max_drops = MAX_FRAME_DROPS.swap(0, Relaxed);
    let max_making = MAX_MAKING.swap(0, Relaxed);
    PREV_DROPPED.store(0, Relaxed);
    SPIKE_WINDOW_FRAMES.store(0, Relaxed);
    SPIKE_BASELINE_SUM.store(0, Relaxed);

    tracing::info!(
        frames = frames as u64,
        state_sync_fix = state_sync_fix(),
        desc_page_boundary = desc_page_boundary(),
        tex_slot_safe = tex_slot_safe(),
        stale_rt,
        stale_dsv,
        placed_src,
        placed_rdr,
        desc_straddle,
        flip_unmapped,
        replaced_held,
        max_frame_drops = max_drops,
        max_making,
        unintended_drops_per_frame = format_args!("{:.1}", (dropped_per_frame - left_out_per_frame).max(0.0)),
        "flicker diag (VICTORY_FLICKER_DIAG=1)"
    );
}

/// Pure helper mirroring `draw::State`'s epoch-checked RT/DSV state sync rule so
/// unit tests can verify invalidation without needing a live D3D12 device.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateSyncCache {
    pub(crate) list_ptr: usize,
    pub(crate) targets_synced: bool,
    pub(crate) targets_epoch: u64,
    pub(crate) last_depth_state: u32,
    pub(crate) depth_epoch: u64,
}

impl StateSyncCache {
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.targets_synced = false;
        self.targets_epoch = 0;
        self.last_depth_state = 0;
        self.depth_epoch = 0;
    }

    /// Returns whether render targets must be transitioned for `(list_ptr, epoch)`.
    /// With `fix == false`, reproduces the legacy `targets_synced` boolean rule exactly.
    #[inline]
    pub(crate) fn needs_targets_sync(&self, list_ptr: usize, epoch: u64, fix: bool) -> bool {
        if !fix {
            return !self.targets_synced;
        }
        !self.targets_synced || self.list_ptr != list_ptr || self.targets_epoch != epoch
    }

    #[inline]
    pub(crate) fn mark_targets_synced(&mut self, list_ptr: usize, post_epoch: u64) {
        self.list_ptr = list_ptr;
        self.targets_synced = true;
        self.targets_epoch = post_epoch;
    }

    /// Returns whether the depth target must be transitioned to `wanted` for `(list_ptr, epoch)`.
    /// With `fix == false`, reproduces the legacy `wanted != last_depth_state` rule exactly.
    #[inline]
    pub(crate) fn needs_depth_sync(&self, list_ptr: usize, epoch: u64, wanted: u32, fix: bool) -> bool {
        if !fix {
            return wanted != self.last_depth_state;
        }
        wanted != self.last_depth_state || self.list_ptr != list_ptr || self.depth_epoch != epoch
    }

    #[inline]
    pub(crate) fn mark_depth_synced(&mut self, list_ptr: usize, post_epoch: u64, state: u32) {
        self.list_ptr = list_ptr;
        self.last_depth_state = state;
        self.depth_epoch = post_epoch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_off_when_unset() {
        assert!(!parse_flag(None));
        assert!(!parse_flag(Some("")));
        assert!(!parse_flag(Some("0")));
        assert!(!parse_flag(Some("false")));
        assert!(!parse_flag(Some("2")));
        assert!(parse_flag(Some("1")));
        assert!(parse_flag(Some(" 1 ")));
    }

    #[test]
    fn state_sync_cache_catches_intervening_transitions_when_fixed() {
        const DEPTH_WRITE: u32 = 0x10;
        let list_a = 0x1000usize;
        let list_b = 0x2000usize;
        let mut cache = StateSyncCache::default();

        // First draw on list_a at epoch 10: both legacy and fixed sync RT and depth.
        assert!(cache.needs_targets_sync(list_a, 10, false));
        assert!(cache.needs_targets_sync(list_a, 10, true));
        cache.mark_targets_synced(list_a, 11);
        assert!(cache.needs_depth_sync(list_a, 11, DEPTH_WRITE, true));
        cache.mark_depth_synced(list_a, 12, DEPTH_WRITE);

        // Consecutive draw with no intervening transition (epoch stays 12):
        // targets_epoch was 11 and depth bumped to 12; re-sync targets once to observe 12,
        // then steady state needs zero transitions.
        assert!(cache.needs_targets_sync(list_a, 12, true));
        cache.mark_targets_synced(list_a, 12);
        assert!(!cache.needs_targets_sync(list_a, 12, true));
        assert!(!cache.needs_depth_sync(list_a, 12, DEPTH_WRITE, true));

        // Intervening ambient / readable / before_shown_target / CopyResource transitions
        // bump list_a's state_epoch to 13.
        assert!(!cache.needs_targets_sync(list_a, 13, false), "legacy misses intervening RT transition");
        assert!(!cache.needs_depth_sync(list_a, 13, DEPTH_WRITE, false), "legacy misses intervening DSV transition");
        assert!(cache.needs_targets_sync(list_a, 13, true), "fix catches intervening RT transition");
        assert!(cache.needs_depth_sync(list_a, 13, DEPTH_WRITE, true), "fix catches intervening DSV transition");

        // Switching to a different HostList also invalidates even if epoch happened to match.
        cache.mark_targets_synced(list_a, 13);
        cache.mark_depth_synced(list_a, 13, DEPTH_WRITE);
        assert!(cache.needs_targets_sync(list_b, 13, true));
        assert!(cache.needs_depth_sync(list_b, 13, DEPTH_WRITE, true));
    }

    #[test]
    fn drop_spike_predicate_distinguishes_steady_vs_spike() {
        assert!(!is_drop_spike(0, 0, 0));
        assert!(!is_drop_spike(10, 0, 0), "small noise below 16 threshold ignored");
        assert!(is_drop_spike(16, 0, 0));
        assert!(!is_drop_spike(90, 0, 80), "steady baseline drops are not a spike");
        assert!(is_drop_spike(170, 0, 80), "2x baseline + >=16 is a spike");
        assert!(is_drop_spike(1, 2, 80), "any drop with pending PSO build is flagged");
    }

    #[test]
    fn rt_stalls_v2_rt_default_flag_is_non_rt_invariant_and_rt_rollbackable() {
        // Non-RT path: OFF when unset, ON only if explicitly =1.
        assert!(!parse_rt_default_flag(None, false));
        assert!(!parse_rt_default_flag(Some("0"), false));
        assert!(parse_rt_default_flag(Some("1"), false));
        // RT path (`VICTORY_HW_RT=1`): ON when unset, OFF when rolled back with =0.
        assert!(parse_rt_default_flag(None, true));
        assert!(parse_rt_default_flag(Some("1"), true));
        assert!(!parse_rt_default_flag(Some("0"), true));
    }
}
