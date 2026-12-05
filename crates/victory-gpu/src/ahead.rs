//! Buffers of 64 KiB made ahead of the title's need for them.
//!
//! Every title buffer gets a copy of the host's, rounded up to 64 KiB, and with
//! `VICTORY_CARD_BUFFERS` a second one in the card's memory. Making one pair takes about
//! 0.8 ms (two committed resources, each waited for until its memory is there), and the title
//! asks for thousands in the frame a scene starts in: the first frame with a 3D scene of a new
//! game made 3,450 of them and stood for 2.8 s of its 4 s over them alone (run full1,
//! 2026-11-27, RTX 4070 SUPER + Ryzen 7 7800X3D), and while a scene streams in about a
//! thousand a second are made by the threads a frame waits for.
//!
//! A thread of low priority makes them while the title shows its logos and keeps some in
//! store afterwards (`VICTORY_BUFFERS_AHEAD=<n>`: that many at first, at most 1024 kept
//! afterwards; default 4096; `0`: none, every buffer is made when it is asked for, as before).
//! A buffer taken from here is what [`crate::host::Host::shared_buffer`] or
//! [`crate::host::Host::uav_buffer`] would have made then: new, zeroed, its memory there.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The size of the buffers made ahead: what a title buffer of up to 64 KiB is rounded to.
pub(crate) const SIZE: u64 = 1 << 16;

/// Kept in store once the first lot is made.
const KEPT: usize = 1024;

/// Kept in store once the first lot is made under `VICTORY_VRAM_TIGHT=1`.
const KEPT_TIGHT: usize = 256;

/// Shared CPU buffer reserve under `VICTORY_NO_MIRROR=1` (8 MiB vs 256 MiB):
/// card-backed 64 KiB buffers use `CardCpu::Lazy` instead of `shared_buffer`.
const NO_MIRROR_SHARED_CAP: usize = 128;

/// A buffer the CPU maps, and where.
struct Shared(ID3D12Resource, usize);

// SAFETY: D3D12 objects are free-threaded; the address is of the buffer's own mapping, which
// lives as long as it does.
unsafe impl Send for Shared {}

struct Card(ID3D12Resource);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Card {}

static SHARED: Mutex<Vec<Shared>> = Mutex::new(Vec::new());
static CARD: Mutex<Vec<Card>> = Mutex::new(Vec::new());
/// Whether the title's buffers get a side in the card's memory (seen by `crate::shadow`).
static CARD_WANTED: AtomicBool = AtomicBool::new(false);
/// Taken from the store: buffers the CPU maps, buffers on the card.
static TAKEN: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

fn explicit_first() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_BUFFERS_AHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok())
    })
}

fn card_targets(explicit: Option<usize>, tight: bool) -> (usize, usize) {
    let initial = explicit.unwrap_or(if tight { 512 } else { 4096 }).min(16384);
    let kept = initial.min(if tight { KEPT_TIGHT } else { KEPT });
    (initial, kept)
}

fn shared_targets(explicit: Option<usize>, tight: bool) -> (usize, usize) {
    let initial = explicit.unwrap_or(if tight { 1024 } else { 4096 }).min(16384);
    let kept = initial.min(if tight { KEPT_TIGHT } else { KEPT });
    (initial, kept)
}

fn effective_shared_want(want_shared: usize, no_mirror: bool) -> usize {
    if no_mirror { want_shared.min(NO_MIRROR_SHARED_CAP) } else { want_shared }
}

fn card_room_ceiling(budget: u64, room_line: u64, tight: bool) -> u64 {
    let base = budget / 100 * 70;
    if tight {
        base.min(room_line.saturating_sub(budget / 10))
    } else {
        base
    }
}

fn trim_vec<T>(items: &mut Vec<T>, keep: usize) -> Vec<T> {
    if items.len() <= keep {
        return Vec::new();
    }
    items.split_off(keep)
}

/// Drops idle pre-allocated card buffers past `keep` outside the lock so VRAM
/// returns to Windows immediately under pressure (`VICTORY_VRAM_TIGHT=1`).
pub(crate) fn trim_card(keep: usize) -> usize {
    let excess = {
        let mut card = CARD.lock().unwrap_or_else(|e| e.into_inner());
        trim_vec(&mut card, keep)
    };
    let n = excess.len();
    crate::host::sweeper::drop_paced("the blocks' room", excess, 8);
    n
}

fn first() -> usize {
    let tight = crate::residency::vram_tight();
    let (card_init, _) = card_targets(explicit_first(), tight);
    let (shared_init, _) = shared_targets(explicit_first(), tight);
    card_init.max(shared_init)
}

/// Starts the thread that makes the buffers, once. Called when the first title buffer of any
/// size gets a copy in the card's memory ([`want_card`]), which is in a run's first second:
/// the store is full long before the first frame with a scene (started at the first buffer of
/// [`SIZE`], as until run v1q of 2026-11-27, it was 46 s into the run and 2 s before that
/// frame: 1,806 of its 3,674 buffers were still made when asked for).
///
/// Not at the first buffer of ours of any kind: the tools make such buffers too, and `victory
/// warm` starts a process for every 40 pipelines. With 4,096 buffers made in each of them it
/// compiled 18 pipelines a second in place of 350 (2026-11-27, 88,604 pipelines).
pub(crate) fn start() {
    if first() == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if std::thread::Builder::new().name("victory-ahead".into()).spawn(fill).is_err() {
            tracing::warn!("no thread for the buffers made ahead: each is made when it is asked for");
        }
    });
}

/// Says that the title's buffers get a side in the card's memory, so such buffers are made
/// ahead from now on.
pub(crate) fn want_card() {
    CARD_WANTED.store(true, Ordering::Relaxed);
    start();
}

/// For the memory line of the spare pools (`crate::copystat`): the buffers
/// in store now, the CPU's and the card's (each of [`SIZE`]); `None` where
/// the lock is busy (only tried, one at a time).
pub(crate) fn in_store() -> [Option<usize>; 2] {
    [SHARED.try_lock().ok().map(|s| s.len()), CARD.try_lock().ok().map(|c| c.len())]
}

/// A buffer of [`SIZE`] the CPU maps, if one is in store.
pub(crate) fn shared() -> Option<(ID3D12Resource, *mut u8)> {
    if first() == 0 {
        return None;
    }
    let made = SHARED.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[0].fetch_add(1, Ordering::Relaxed);
    Some((made.0, made.1 as *mut u8))
}

/// A buffer of [`SIZE`] in the card's memory, if one is in store. Asking says that the
/// title's buffers get such a side, so they are made ahead from now on.
pub(crate) fn card() -> Option<ID3D12Resource> {
    if first() == 0 {
        return None;
    }
    CARD_WANTED.store(true, Ordering::Relaxed);
    let made = CARD.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    TAKEN[1].fetch_add(1, Ordering::Relaxed);
    Some(made.0)
}

fn fill() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
        if crate::cores::slow_cores_bg() || crate::cores::ccd1_offload() {
            crate::cores::keep_off_the_frames_cores("victory-ahead");
        }
    }
    // (The first buffer may be asked for while the host is still being set up.)
    let mut waited = 0;
    let host = loop {
        if let Some(host) = crate::host::host() {
            break host;
        }
        waited += 1;
        if waited > 1200 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let began = std::time::Instant::now();
    let tight = crate::residency::vram_tight();
    let explicit = explicit_first();
    let (mut want_shared, kept_shared) = shared_targets(explicit, tight);
    let (mut want_card, kept_card) = card_targets(explicit, tight);
    let mut said = false;
    loop {
        let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner()).len();
        let card = CARD.lock().unwrap_or_else(|e| e.into_inner()).len();
        let card_wanted = CARD_WANTED.load(Ordering::Relaxed);
        // On the card only while it has room to spare: a store there must not take what
        // textures need (seven tenths of the budget; the title's own copies stop at eight).
        let card_budget_slots = if card_wanted {
            match host.video_memory() {
                Some([budget, used, ..]) => {
                    let ceiling = card_room_ceiling(budget, crate::resource::room_line(budget), tight);
                    (ceiling.saturating_sub(used) / SIZE) as usize
                }
                None => usize::MAX,
            }
        } else {
            0
        };
        let card_room = card_budget_slots > 0;
        // With `VICTORY_NO_MIRROR=1`, card-backed 64 KiB buffers use `CardCpu::Lazy`
        // (MEM_RESERVE) instead of `shared_buffer(64 KiB)`, so pre-allocating 4,096
        // shared CPU buffers (256 MiB) would sit unused. Keep a 128-buffer (8 MiB)
        // reserve for non-card buffers while keeping full `ahead::CARD`.
        let eff_want_shared = effective_shared_want(want_shared, crate::shadow::no_mirror_active());
        let (more_shared, more_card) = (shared < eff_want_shared, card < want_card && card_room);
        if !more_shared && !more_card {
            if !said && shared >= eff_want_shared && (card >= want_card || !card_room) && card_wanted {
                said = true;
                tracing::info!(
                    "buffers of 64 KiB made ahead (VICTORY_BUFFERS_AHEAD={}): {} the CPU maps, {} on the card, in store {:.1} s after \
                     the first title buffer got its copy on the card; taken meanwhile {} and {}; from now on {} / {} are kept",
                    first(),
                    shared,
                    card,
                    began.elapsed().as_secs_f64(),
                    TAKEN[0].load(Ordering::Relaxed),
                    TAKEN[1].load(Ordering::Relaxed),
                    effective_shared_want(kept_shared, crate::shadow::no_mirror_active()),
                    kept_card
                );
                want_shared = kept_shared;
                want_card = kept_card;
            }
            std::thread::sleep(std::time::Duration::from_millis(if said { 20 } else { 50 }));
            continue;
        }
        if crate::host::resident_fast() {
            const AHEAD_BATCH: usize = 32;
            if more_shared {
                let n = (eff_want_shared - shared).min(AHEAD_BATCH);
                let mut batch = Vec::with_capacity(n);
                for _ in 0..n {
                    let Some((buffer, data)) = host.shared_buffer_now(SIZE) else { break };
                    batch.push(Shared(buffer, data as usize));
                }
                if !batch.is_empty() {
                    SHARED.lock().unwrap_or_else(|e| e.into_inner()).extend(batch);
                }
            }
            if more_card {
                let n = (want_card - card).min(AHEAD_BATCH).min(card_budget_slots);
                let batch = host.uav_buffers_batch(SIZE, n);
                if !batch.is_empty() {
                    CARD.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(batch.into_iter().map(Card));
                }
            }
            continue;
        }
        if more_shared
            && let Some((buffer, data)) = host.shared_buffer_now(SIZE)
        {
            SHARED.lock().unwrap_or_else(|e| e.into_inner()).push(Shared(buffer, data as usize));
        }
        if more_card
            && let Some(buffer) = host.uav_buffer(SIZE)
        {
            CARD.lock().unwrap_or_else(|e| e.into_inner()).push(Card(buffer));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_tight_shrinks_ahead_targets_and_trims_idle_buffers() {
        // Unset parity: exact rel/v2.2-tester targets.
        assert_eq!(card_targets(None, false), (4096, 1024));
        assert_eq!(shared_targets(None, false), (4096, 1024));
        assert_eq!(card_targets(Some(0), false), (0, 0));
        // Tight mode: 32 MiB initial card store (512) -> 16 MiB kept (256), saving 224 MiB at load.
        assert_eq!(card_targets(None, true), (512, 256));
        assert_eq!(shared_targets(None, true), (1024, 256));
        // Explicit VICTORY_BUFFERS_AHEAD still overrides.
        assert_eq!(card_targets(Some(128), true), (128, 128));
        assert_eq!(card_targets(Some(0), true), (0, 0));

        let budget = 7000u64 << 20;
        let line_80 = budget / 100 * 80;
        let line_74 = budget / 100 * 74;
        assert_eq!(card_room_ceiling(budget, line_80, false), budget / 100 * 70);
        assert_eq!(card_room_ceiling(budget, line_80, true), budget / 100 * 70);
        assert_eq!(card_room_ceiling(budget, line_74, true), line_74 - budget / 10);

        let mut v: Vec<u32> = (0..100).collect();
        let excess = trim_vec(&mut v, 64);
        assert_eq!(v.len(), 64);
        assert_eq!(excess.len(), 36);
        assert!(trim_vec(&mut v, 64).is_empty());
    }

    #[test]
    fn ram_stack_ahead_no_mirror_caps_shared_with_and_without_vram_tight() {
        // Default unset: full 4096 -> 1024.
        let (init, kept) = shared_targets(None, false);
        assert_eq!(effective_shared_want(init, false), 4096);
        assert_eq!(effective_shared_want(kept, false), 1024);
        // NO_MIRROR=1 caps ahead::SHARED to 128 (8 MiB instead of 256 MiB / 64 MiB).
        assert_eq!(effective_shared_want(init, true), 128);
        assert_eq!(effective_shared_want(kept, true), 128);
        // NO_MIRROR=1 + VRAM_TIGHT=1 also stays capped at 128 while honoring smaller explicit caps.
        let (t_init, t_kept) = shared_targets(None, true);
        assert_eq!(effective_shared_want(t_init, true), 128);
        assert_eq!(effective_shared_want(t_kept, true), 128);
        assert_eq!(effective_shared_want(64, true), 64);
        assert_eq!(effective_shared_want(0, true), 0);
    }
}
