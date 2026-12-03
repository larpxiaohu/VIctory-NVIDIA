//! Fault-triggered evidence from the shared submission recorder.
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::core::Interface;
pub(super) const DUMP_AT_S: u64 = 10;
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STALL_EVIDENCE").as_deref() == Ok("1"))
}

static WATCHER: OnceLock<fn() -> String> = OnceLock::new();
pub fn watcher(describe: fn() -> String) {
    let _ = WATCHER.set(describe);
}

/// The stall a wait on the fence at `raw`, stuck at `completed`, is part
/// of: a lost device (removed, or a fence reading `u64::MAX`) is one stall
/// whatever fence shows it; otherwise the fence and its value.
fn stall_key(raw: usize, completed: u64, removed: bool) -> (usize, u64) {
    if removed || completed == u64::MAX {
        (0, u64::MAX)
    } else {
        (raw, completed)
    }
}

fn claim(seen: &mut Vec<(usize, u64)>, key: (usize, u64)) -> bool {
    if seen.contains(&key) || (seen.len() >= 4 && key != (0, u64::MAX)) {
        return false;
    }
    seen.push(key);
    true
}

fn report(context: &str, key: (usize, u64), wait: Option<(u64, u64, u64)>) {
    static SEEN: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    if !claim(&mut SEEN.lock().unwrap_or_else(|e| e.into_inner()), key) {
        return;
    }
    let watcher = WATCHER.get().map(|describe| describe());
    let line = super::LINE
        .try_lock()
        .ok()
        .map(|l| (l.line.len(), l.lists, l.target, l.settling));
    let history = super::last_file::stall_details();
    tracing::error!(
        context,
        removed = (key == (0, u64::MAX)),
        ?wait,
        ?line,
        ?watcher,
        "card stall evidence (wait = completed, target, seconds):\n{history}"
    );
}

pub(super) fn removed() {
    if on() {
        report("device removed", (0, u64::MAX), None);
    }
}

pub(super) fn dump(
    context: &str,
    fence: &ID3D12Fence,
    completed: u64,
    target: u64,
    idle_s: u64,
    removed: bool,
) {
    if on() {
        report(
            context,
            stall_key(fence.as_raw() as usize, completed, removed),
            Some((completed, target, idle_s)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concurrent_waits_report_each_stalled_value_once() {
        let mut seen = Vec::new();
        for (ptr, value, expected) in [(1, 2, true), (2, 3, true), (1, 2, false), (1, 3, true)] {
            assert_eq!(claim(&mut seen, stall_key(ptr, value, false)), expected);
        }
    }

    #[test]
    fn different_fences_and_the_removal_handler_report_one_loss() {
        let mut seen = vec![(1, 1), (1, 2), (1, 3), (1, 4)];
        assert!(claim(&mut seen, stall_key(1, u64::MAX, false)));
        assert!(!claim(&mut seen, stall_key(2, 4, true)));
        assert!(!claim(&mut seen, (0, u64::MAX)));
    }
}
