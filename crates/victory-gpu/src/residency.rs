//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

/// The PC's memory free now, in bytes (0 if Windows does not say).
pub(crate) fn physical_free() -> u64 {
    memory_status().map_or(0, |s| s.ullAvailPhys)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// How long host copies of placed textures whose title memory is no longer
/// mapped may stay cached, when the PC's own memory is tight: 5 s below a
/// quarter of RAM (at most 16 GiB left), 1 s below 8 GiB. `None`: enough
/// host memory, keep the card's 10-minute rule.
///
/// The card's rule ([`crate::host::vram_keep_below`]) only looks at VRAM;
/// on a 64 GB host with 14 GB left it kept 12.8 GB of host textures, 5.2 GB
/// of them for title memory that was unmapped. Only unmapped copies are
/// taken, so mapped, hot textures keep the full cache.
/// `VICTORY_HOST_TEXTURE_SWEEP=0` restores the card-only rule.
pub(crate) fn host_texture_idle_ms() -> Option<u64> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HOST_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return None;
    }
    host_texture_idle_for(headroom()?, total_physical())
}

pub(crate) fn host_room_low() -> bool {
    host_texture_idle_ms().is_some()
}

fn total_physical() -> u64 {
    static TOTAL: OnceLock<u64> = OnceLock::new();
    *TOTAL.get_or_init(|| memory_status().map_or(0, |s| s.ullTotalPhys))
}

fn host_texture_idle_for(head: u64, total: u64) -> Option<u64> {
    if total == 0 {
        return None;
    }
    let line = (total / 4).min(16 * GIB);
    if head < 8 * GIB {
        Some(1_000)
    } else if head < line {
        Some(5_000)
    } else {
        None
    }
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

/// `VICTORY_VRAM_TIGHT=1` (off by default): 8 GB VRAM-saving and residency suite
/// that keeps 100% full texture resolution and mip detail:
/// - pooled indirect batch buffers (`VICTORY_INDIRECT_POOL`, ~180 MiB saved) + pressure trim
/// - 16 MiB small-texture heap blocks (`pool::SMALL`), fullest-first packing, and room-line-aligned spare limits
/// - smaller/trimmed `ahead::CARD` buffer store, `card_steps::POOL`, and idle list reclaim under VRAM pressure
/// - `D3D12_RESIDENCY_PRIORITY_HIGH` on hot per-frame targets and card UAV buffers
/// - OOM-safe copy-queue abort in `texture::ahead` (never flips unuploaded black GPU memory as DONE)
pub(crate) fn vram_tight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_vram_tight(std::env::var("VICTORY_VRAM_TIGHT").ok().as_deref());
        if on {
            tracing::info!(
                "8 GB VRAM-tight mode on (VICTORY_VRAM_TIGHT=1): pooled indirect buffers, 16 MiB small-texture heaps, \
                 fullest-first packing, room-line spare limits, smaller/trimmed ahead & transient VRAM pools, HIGH residency \
                 priority on hot targets, and OOM-safe ahead-upload abort"
            );
        }
        on
    })
}

fn parse_vram_tight(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether transient VRAM pools should trim to their hot floor under
/// `VICTORY_VRAM_TIGHT=1`: whenever the texture queue has no room or DXGI local
/// usage is within 5% of `room_line` (or above it).
pub(crate) fn vram_tight_pressure(memory: Option<[u64; 4]>, room_line: u64, room_ok: bool) -> bool {
    if !room_ok {
        return true;
    }
    let Some([budget, used, ..]) = memory else {
        return false;
    };
    if budget == 0 {
        return false;
    }
    used >= room_line.saturating_sub(budget / 20)
}

/// Maximum share of DXGI local VRAM budget (`50..=95`, default `80`) up to which
/// `shadow::window_mapped_for` places loose windows in Resizable BAR VRAM
/// (`VICTORY_WINDOWS_BAR_CEIL_PERCENT`). Unset = `80` (original `budget / 10 * 8`).
#[cfg(windows)]
pub(crate) fn windows_bar_ceil_percent() -> u64 {
    static PCT: OnceLock<u64> = OnceLock::new();
    *PCT.get_or_init(|| {
        parse_windows_bar_ceil_percent(std::env::var("VICTORY_WINDOWS_BAR_CEIL_PERCENT").ok().as_deref())
    })
}

fn parse_windows_bar_ceil_percent(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map_or(80, |pct| pct.clamp(50, 95))
}

/// Byte ceiling in DXGI local VRAM budget for BAR-mapped loose windows.
/// Returns exact `budget / 10 * 8` when `pct == 80` (baseline parity),
/// otherwise `budget / 100 * pct` capped below `budget.saturating_sub(keep_free)`
/// so BAR window allocations never encroach on `VICTORY_TEXTURE_KEEP_FREE_MB`.
pub(crate) fn windows_bar_ceiling_bytes(budget: u64, pct: u64, keep_free: u64) -> u64 {
    if pct == 80 {
        return budget / 10 * 8;
    }
    let raw = budget / 100 * pct.clamp(50, 95);
    if keep_free > 0 {
        raw.min(budget.saturating_sub(keep_free))
    } else {
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_tight_defaults_off_and_detects_pressure_near_room_line() {
        assert!(!parse_vram_tight(None));
        assert!(!parse_vram_tight(Some("")));
        assert!(!parse_vram_tight(Some("0")));
        assert!(!parse_vram_tight(Some("true")));
        assert!(parse_vram_tight(Some("1")));
        assert!(parse_vram_tight(Some(" 1 ")));

        let budget = 7000 * MIB;
        let line = budget / 100 * 80; // 5600 MiB (CARD8)
        // Below 75% (line - 5%): no pressure trim when room_ok.
        assert!(!vram_tight_pressure(Some([budget, 5200 * MIB, 0, 0]), line, true));
        // At 75% (line - 5%): starts trimming transient VRAM pools before hitting 80%.
        assert!(vram_tight_pressure(Some([budget, line - budget / 20, 0, 0]), line, true));
        // Whenever room() is false: always trim even if local usage is unknown.
        assert!(vram_tight_pressure(None, line, false));
        assert!(!vram_tight_pressure(None, line, true));
    }

    #[test]
    fn ram_stack_vram_tight_pressure_detection() {
        vram_tight_defaults_off_and_detects_pressure_near_room_line();
    }

    #[test]
    fn ram16_vram_bar_ceiling_defaults_to_baseline_80_and_respects_keep_free() {
        assert_eq!(parse_windows_bar_ceil_percent(None), 80);
        assert_eq!(parse_windows_bar_ceil_percent(Some("")), 80);
        assert_eq!(parse_windows_bar_ceil_percent(Some("bad")), 80);
        assert_eq!(parse_windows_bar_ceil_percent(Some("88")), 88);
        assert_eq!(parse_windows_bar_ceil_percent(Some(" 85 ")), 85);
        assert_eq!(parse_windows_bar_ceil_percent(Some("10")), 50);
        assert_eq!(parse_windows_bar_ceil_percent(Some("99")), 95);

        let budget_desktop = 7168 * MIB;
        let budget_laptop = 7350 * MIB;
        // Default 80%: exact baseline budget / 10 * 8 even if keep_free is set.
        assert_eq!(windows_bar_ceiling_bytes(budget_desktop, 80, 512 * MIB), budget_desktop / 10 * 8);
        // Mode 16 8 GB FG-OFF (88% with 256 MiB keep-free): stays well below budget - 256 MiB.
        assert_eq!(windows_bar_ceiling_bytes(budget_desktop, 88, 256 * MIB), budget_desktop / 100 * 88);
        assert_eq!(windows_bar_ceiling_bytes(budget_laptop, 88, 256 * MIB), budget_laptop / 100 * 88);
        assert!(windows_bar_ceiling_bytes(budget_laptop, 88, 256 * MIB) < budget_laptop - 256 * MIB);
        // Large keep-free backstop caps BAR ceiling so BAR never encroaches on keep-free.
        assert_eq!(windows_bar_ceiling_bytes(budget_desktop, 95, 1024 * MIB), budget_desktop - 1024 * MIB);
        // Zero budget never underflows.
        assert_eq!(windows_bar_ceiling_bytes(0, 88, 256 * MIB), 0);
    }

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn host_texture_idle_follows_host_commit_not_only_the_card() {
        assert_eq!(host_texture_idle_for(20 * GIB, 64 * GIB), None);
        assert_eq!(host_texture_idle_for(16 * GIB, 64 * GIB), None);
        assert_eq!(host_texture_idle_for(15 * GIB, 64 * GIB), Some(5_000));
        assert_eq!(host_texture_idle_for(8 * GIB, 64 * GIB), Some(5_000));
        assert_eq!(host_texture_idle_for(7 * GIB, 64 * GIB), Some(1_000));
        assert_eq!(host_texture_idle_for(9 * GIB, 32 * GIB), None);
        assert_eq!(host_texture_idle_for(7 * GIB, 32 * GIB), Some(1_000));
        assert_eq!(host_texture_idle_for(1 * GIB, 0), None);
    }
}
