//! Full UAV waits in one host command-list recording.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

/// Default off. Upstream ccf92026 counted about 1,850 candidate waits per
/// frame; 432bca45 also removed single clamps' trailing global wait.
/// Sample at recording boundaries so work recorded in a disabled phase
/// cannot leave a stale "quiet" decision when A/B enables it again.
fn enabled() -> bool {
    crate::asked_for!("VICTORY_QUIET_WAITS")
}

const OFF: u8 = 0;
const NEED_WAIT: u8 = 1;
const QUIET: u8 = 2;

pub(crate) struct QuietWaits(AtomicU8);

static KEPT: AtomicU64 = AtomicU64::new(0);
static OMITTED: AtomicU64 = AtomicU64::new(0);

impl QuietWaits {
    pub(super) fn new() -> Self {
        Self(AtomicU8::new(if enabled() { NEED_WAIT } else { OFF }))
    }

    pub(crate) fn restart(&self) {
        self.begin(enabled());
    }

    fn begin(&self, on: bool) {
        let initial = if on { NEED_WAIT } else { OFF };
        if self.0.load(Relaxed) != initial {
            self.0.store(initial, Relaxed);
        }
    }

    /// A call can record work, including opaque work or a held execution.
    /// Conservatively retain the next wait even across read-only shaders.
    pub(crate) fn work(&self) {
        if self.0.load(Relaxed) == QUIET {
            self.0.store(NEED_WAIT, Relaxed);
        }
    }

    /// Called only after validation, immediately before recording a full
    /// wait. A host list has a single recorder throughout this decision.
    pub(crate) fn keep(&self) -> bool {
        match self.0.load(Relaxed) {
            OFF => true,
            QUIET => {
                OMITTED.fetch_add(1, Relaxed);
                false
            }
            _ => {
                self.0.store(QUIET, Relaxed);
                KEPT.fetch_add(1, Relaxed);
                true
            }
        }
    }

    /// The scratch transition orders the single clamp's writes before
    /// ExecuteIndirect. Keep its budget write pending for the next wait.
    pub(crate) fn keep_clamp_tail(&self) -> bool {
        if self.0.load(Relaxed) == OFF {
            return true;
        }
        self.work();
        OMITTED.fetch_add(1, Relaxed);
        false
    }
}

pub(super) fn per_frame(frames: f64) -> [f64; 2] {
    [&KEPT, &OMITTED].map(|counter| {
        if counter.load(Relaxed) == 0 { 0.0 } else { counter.swap(0, Relaxed) as f64 / frames }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_adjacent_waits_in_an_enabled_recording_can_fold() {
        let waits = QuietWaits(AtomicU8::new(OFF));
        assert!(waits.keep() && waits.keep_clamp_tail() && waits.keep());
        waits.begin(true);
        assert!(waits.keep());
        assert!(!waits.keep());
        waits.work();
        assert!(waits.keep());
        assert!(!waits.keep_clamp_tail());
        assert!(waits.keep());
        waits.begin(true);
        assert!(waits.keep());
        waits.begin(false);
        waits.work();
        assert!(waits.keep() && waits.keep());
        waits.begin(true);
        assert!(waits.keep());
    }
}
