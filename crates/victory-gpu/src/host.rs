//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use crate::frame_trace::refresh_probe::{self as probe, Phase};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Context;
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WAIT_TIMEOUT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::queue::{RecordedWrite, Written};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// With [`relay_copy`]: the card's copy queue and the list for it, made
    /// once ([`Host::relay_copying`]); `None` inside if they could not be.
    relay_copying: OnceLock<Option<(Prelude, ID3D12CommandQueue)>>,
    /// Permanent 256-byte zero-initialized GPU buffer for zero-padding tail
    /// bytes of reused `placed_cbv` slots (`VICTORY_RESIDENT_FAST=1`).
    zero_pad_256: OnceLock<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> = Mutex::new(std::collections::VecDeque::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
    /// Batched resources retired once per translated list chunk (`VICTORY_KEEP_REF_LOCAL=1`).
    Resources(Vec<ID3D12Resource>),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

#[cfg(test)]
thread_local! {
    static SUBMIT_HOTPATH_V2_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SUBMIT_HOTPATH_V2=1` (strictly off when unset): enables the V2
/// submit-thread hot-path optimizations across under-flight merging, card-step
/// planning/recording/slots, card-memory copies/sender recording, and
/// write-watch span/guard fast paths. Optional pillar sub-switches
/// (`VICTORY_SUBMIT_V2_UNDER`, `_STEPS`, `_COPIES`, `_WATCH` set to `0`) can
/// disable individual pillars when the master switch is on.
pub(crate) fn submit_hotpath_v2() -> bool {
    #[cfg(test)]
    if let Some(over) = SUBMIT_HOTPATH_V2_OVERRIDE.get() {
        return over;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SUBMIT_HOTPATH_V2").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_SUBMIT_HOTPATH_V2=1: submit-thread hot-path V2 optimizations enabled");
        }
        on
    })
}

/// Pillar 1 (`VICTORY_SUBMIT_HOTPATH_V2=1`, disable with `VICTORY_SUBMIT_V2_UNDER=0`):
/// zero-alloc scratch-reused 4 KiB dirty-subrange `merge_under_writes`, inline
/// long-run tracking, word-level guard/publish fast paths, and lock-free
/// `each_under` claiming.
#[inline]
pub(crate) fn submit_v2_under() -> bool {
    if !submit_hotpath_v2() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_V2_UNDER").is_none_or(|v| v != "0"))
}

/// Pillar 2 (`VICTORY_SUBMIT_HOTPATH_V2=1`, disable with `VICTORY_SUBMIT_V2_STEPS=0`):
/// fast `cut_for` rejection, single-pass fills-only card-step planner,
/// zero-bloat 256-byte `CopyBufferRegion` coalescing, cached buffer GPU VA,
/// and `KeepRefScope`-batched parallel constant-slot updates.
#[inline]
pub(crate) fn submit_v2_steps() -> bool {
    if !submit_hotpath_v2() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_V2_STEPS").is_none_or(|v| v != "0"))
}

/// Pillar 3 (`VICTORY_SUBMIT_HOTPATH_V2=1`, disable with `VICTORY_SUBMIT_V2_COPIES=0`):
/// `joined_fast`/`Arc`-shared `card_dirty`, finer-chunked single-pass `lay_fast`,
/// 256-bit AVX2 WC scatter without `SFENCE`, O(1) `copy_bytes`, O(N)
/// `card_runs_sorted`, and zero-alloc `compare_plan::plan`.
#[inline]
pub(crate) fn submit_v2_copies() -> bool {
    if !submit_hotpath_v2() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_V2_COPIES").is_none_or(|v| v != "0"))
}

/// Pillar 4 (`VICTORY_SUBMIT_HOTPATH_V2=1`, disable with `VICTORY_SUBMIT_V2_WATCH=0`):
/// single `Batch::copy_spans` + delta `extend_copy_spans`/`ask_more`, atomic
/// `KEPT` mirror, zero-alloc `kernel_written_into`, and known non-watchable
/// view filtering in `ask_single_with_gap`.
#[inline]
pub(crate) fn submit_v2_watch() -> bool {
    if !submit_hotpath_v2() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_V2_WATCH").is_none_or(|v| v != "0"))
}

#[cfg(test)]
pub(crate) fn with_submit_hotpath_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = SUBMIT_HOTPATH_V2_OVERRIDE.replace(Some(on));
    let out = f();
    SUBMIT_HOTPATH_V2_OVERRIDE.set(prev);
    out
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    vram_keep_below(budget, used, budget / 100 * 90)
}

/// [`vram_keep`] around the texture queue's line `line` (`crate::resource::room_line`)
/// instead of 90 % of the budget: none go while `used` is 2 % of the budget
/// under it or more, those idle 5 s go down to 5 % under it while it is
/// under 5 % over it, those idle 1.5 s above that. (At a line of 90 %: 88,
/// 85 and 95 %, as [`vram_keep`] was.)
pub(crate) fn vram_keep_below(budget: u64, used: u64, line: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let step = budget / 100;
    let aim = line.saturating_sub(5 * step);
    if used < line.saturating_sub(2 * step) {
        (KEPT_MS, u64::MAX)
    } else if used < line + 5 * step {
        (IDLE_MS, used.saturating_sub(aim))
    } else {
        (SHORT_MS, used.saturating_sub(aim))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// Whether plain buffers are waited for as well ([`wait_resident`]).
/// `VICTORY_WAIT_RESIDENT=textures` waits for texture blocks and textures
/// only: the device losses above lay in texture blocks, and the waits for
/// buffers are most of them (an RTX 4090 run: 59,000 waits, 18.1 s, the
/// longest 1.2 s; on an RTX 3080, 212,000 waits, 60.8 s, Belobug issue #346).
fn wait_resident_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0" && v != "textures"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// [`not_resident`], [`resident`] and [`mapped`] for a plain buffer
/// ([`wait_resident_buffers`]).
fn buffer_not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident_buffers() { not_resident() } else { D3D12_HEAP_FLAG_NONE }
}

#[track_caller]
fn buffer_resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if wait_resident_buffers() { resident(device, object) } else { Ok(()) }
}

#[track_caller]
fn buffer_resident_batch(device: &ID3D12Device, objects: &[ID3D12Pageable]) -> windows::core::Result<()> {
    if wait_resident_buffers() { resident_batch(device, objects) } else { Ok(()) }
}

#[track_caller]
fn buffer_mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if wait_resident_buffers() { mapped(device) } else { Ok(()) }
}

#[cfg(test)]
thread_local! {
    static NOT_ZEROED_IN_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_not_zeroed_in_test(level: Option<u8>) {
    NOT_ZEROED_IN_TEST.set(level);
}

/// How much new memory is made without zeros (`VICTORY_NOT_ZEROED`, default
/// 0: all of it zeroed; port of upstream `599007a38` by `101Leafy`).
/// 1: texture blocks and committed textures the title fills, whose every
/// texel is uploaded before anything reads it. 2: render targets and depth
/// buffers too, which the title clears before use. Never unordered-access
/// textures or buffers.
fn zero_level() -> u8 {
    #[cfg(test)]
    if let Some(v) = NOT_ZEROED_IN_TEST.get() {
        return v;
    }
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_NOT_ZEROED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Whether `VICTORY_NOT_ZEROED` is enabled (> 0).
pub(crate) fn not_zeroed_enabled() -> bool {
    zero_level() != 0
}

/// [`not_resident`], plus not zeroed for memory of `level` (see
/// [`zero_level`]: 1 title-filled textures guaranteed fully written before
/// sampling, 2 targets and depth).
pub(crate) fn fresh(level: u8) -> D3D12_HEAP_FLAGS {
    if level != 0 && zero_level() >= level {
        not_resident() | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
    } else {
        not_resident()
    }
}

#[cfg(test)]
mod not_zeroed_tests {
    use super::*;

    #[test]
    fn fresh_heap_flags_respect_not_zeroed_level() {
        let base = not_resident();
        let nz = base | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;

        // Unset / 0: identical to `not_resident()` for every level.
        NOT_ZEROED_IN_TEST.set(Some(0));
        assert_eq!(fresh(0), base);
        assert_eq!(fresh(1), base);
        assert_eq!(fresh(2), base);

        // Level 1: title-filled textures and texture pool blocks only.
        NOT_ZEROED_IN_TEST.set(Some(1));
        assert_eq!(fresh(0), base);
        assert_eq!(fresh(1), nz);
        assert_eq!(fresh(2), base);

        // Level 2: targets and depth too, never unordered-access (level 0).
        NOT_ZEROED_IN_TEST.set(Some(2));
        assert_eq!(fresh(0), base);
        assert_eq!(fresh(1), nz);
        assert_eq!(fresh(2), nz);

        NOT_ZEROED_IN_TEST.set(None);
    }
}

/// Whether an upload buffer of its own ([`Host::upload_buffer_own`]) is made
/// not resident and then made resident and waited for, as other buffers are
/// (on by default; `VICTORY_WAIT_RESIDENT_UPLOADS=0`: made resident with its
/// creation, not waited for after it; read for each buffer, so `VICTORY_AB`
/// can flip it while the title runs). Upload memory lies in the PC's memory;
/// its buffers are copy sources (staging blocks, textures' staging, list
/// uploads, small boxes drawn over the picture), the bytes a submission
/// sends up, list scratch and a table read through an address that lists
/// recorded after it carry: the system has those lists wait for the memory
/// anyway. The one way into one of our descriptor slots is a scratch
/// chunk's constant view, and only when the chunk is an upload buffer of
/// its own (write-back scratch off or refused, and the pool of blocks off or
/// refused). The wait here was `MakeResident` only, never [`mapped`], so it
/// did not cover that slot either: memory made resident with its creation
/// is no less mapped than memory made resident after it. At world entry the
/// submitting thread waited 0.9-1.2 s here.
fn wait_resident_uploads() -> bool {
    wait_resident_uploads_with(wait_resident_buffers(), crate::toggled!("VICTORY_WAIT_RESIDENT_UPLOADS"))
}

/// [`wait_resident_uploads`] from its two inputs: whether buffers are waited
/// for at all ([`wait_resident_buffers`]) and the switch.
fn wait_resident_uploads_with(buffers: bool, uploads: bool) -> bool {
    buffers && uploads
}

/// `VICTORY_RESIDENCY_UNLOCK=1` (off by default):
/// 1. Moves loose-window (`LOOSE.write()`) and title-buffer (`BUFFERS.write()`)
///    D3D12 resource creation, `MakeResident`, and [`mapped`] waits outside the
///    global map write locks, with per-key in-flight deduplication so concurrent
///    askers of the same window/buffer wait for one allocation (zero duplicate
///    allocations, identical window geometry).
/// 2. Coalesces concurrent [`mapped`] GPU copy-queue fence waits into one batch
///    flush per wave while preserving the strict `MakeResident -> ExecuteCommandLists
///    -> fence complete -> return` happens-before guarantee.
/// 3. Uses `LOOSE.read()` on read-only `LOOSE` scans.
/// Unset = `rel/v2.1-rc2` path untouched.
fn residency_unlock_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

pub(crate) fn residency_unlock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = residency_unlock_from(std::env::var_os("VICTORY_RESIDENCY_UNLOCK").as_deref());
        if on {
            tracing::info!(
                "residency unlock on: loose/buffer creation outside map locks and coalesced mapped() waits (VICTORY_RESIDENCY_UNLOCK=1)"
            );
        }
        on
    })
}

/// `VICTORY_RESIDENT_FAST=1` (off by default): zero-hitch `MakeResident` and
/// [`mapped`] stall reduction:
/// 1. Cross-thread [`ResidentBatch`] coalescing for `MakeResident` calls plus
///    multi-object batching for `ahead.rs` 64 KiB refills and dual-sided
///    window/buffer pairs (`shadow.rs`).
/// 2. Coalesced [`mapped`] GPU copy-queue fence waits (reusing [`MappedBatch`]).
/// 3. Hot working-set floors for `SPARE` (`32 MiB`) and `UPLOAD_SPARE`
///    (`16 MiB`) under normal memory pressure (dropping to `0` on
///    `critical_commit()` or OOM retry), eliminating the ~8,000/run
///    writeback-scratch `MakeResident` churn.
/// 4. Safe `placed_cbv` reuse via `card_spare` with bit-exact 256-byte
///    zero-pad tail copy (`Host::zero_pad_256`), eliminating ~30,000+/run
///    `MakeResident` + `mapped()` waits.
/// Unset = exact `rel/v2.2-tester` path untouched.
fn resident_fast_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

pub(crate) fn resident_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = resident_fast_from(std::env::var_os("VICTORY_RESIDENT_FAST").as_deref());
        if on {
            tracing::info!(
                "fast residency on: batched MakeResident, coalesced mapped(), hot scratch/upload floors, placed_cbv reuse, batched ahead/pair residency (VICTORY_RESIDENT_FAST=1)"
            );
        }
        on
    })
}

static DETILE_ONLY_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Upload buffers of their own made with their creation's residency
/// (`VICTORY_WAIT_RESIDENT_UPLOADS=0`) since the start, and their bytes.
static UPLOADS_UNWAITED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts an upload buffer made without the wait, with a line at the first
/// and every 1,000th.
fn upload_unwaited(size: u64) {
    let n = UPLOADS_UNWAITED[0].fetch_add(1, Ordering::Relaxed) + 1;
    let bytes = UPLOADS_UNWAITED[1].fetch_add(size, Ordering::Relaxed) + size;
    if n == 1 || n.is_multiple_of(1000) {
        tracing::info!(
            "upload buffers made resident with their creation, not waited for (VICTORY_WAIT_RESIDENT_UPLOADS=0), since the start: {n}, {:.1} MB",
            bytes as f64 / 1e6
        );
    }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

/// Coalesces concurrent [`mapped`] waits into one copy-queue flush per wave
/// (`VICTORY_RESIDENCY_UNLOCK=1`). Every caller returning `Ok(_)` is guaranteed
/// that a flush began strictly after that caller entered `run` (hence after its
/// `MakeResident` returned) and completed before `run` returned.
struct MappedBatch<E> {
    state: Mutex<MappedBatchState<E>>,
    cv: std::sync::Condvar,
}

struct MappedBatchState<E> {
    asked: u64,
    done: u64,
    running: bool,
    last_err: Option<(u64, E)>,
}

impl<E: Clone> MappedBatch<E> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(MappedBatchState {
                asked: 0,
                done: 0,
                running: false,
                last_err: None,
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    /// Runs `flush` directly if no flush is in flight, or waits for the next
    /// flush started after this call arrived. Returns `Ok(true)` if this thread
    /// ran `flush`, `Ok(false)` if it rode on another thread's flush.
    fn run(&self, flush: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
        let mut flush = Some(flush);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.asked += 1;
        let my_ticket = state.asked;
        loop {
            if state.done >= my_ticket {
                return Ok(false);
            }
            if let Some((err_at, err)) = &state.last_err
                && *err_at >= my_ticket
            {
                return Err(err.clone());
            }
            if !state.running {
                state.running = true;
                let target = state.asked;
                drop(state);

                struct Reset<'a, E>(&'a MappedBatch<E>);
                impl<E> Drop for Reset<'_, E> {
                    fn drop(&mut self) {
                        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.running = false;
                        self.0.cv.notify_all();
                    }
                }
                let guard = Reset(self);
                let result = flush.take().expect("leader flushes once")();
                std::mem::forget(guard);

                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.running = false;
                match result {
                    Ok(()) => {
                        state.done = state.done.max(target);
                        self.cv.notify_all();
                        return Ok(true);
                    }
                    Err(err) => {
                        state.last_err = Some((target, err.clone()));
                        self.cv.notify_all();
                        return Err(err);
                    }
                }
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Runs one copy-queue flush + fence wait on [`ASIDE`] so all mappings asked
/// for before this call are complete on the GPU when it returns.
fn run_aside_mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        last_file::sent(last_file::Queue::Direct, last_file::Fence::Aside, &a.fence, a.value, last_file::Held { lists: 1, ..Default::default() });
        if !fence_reached(a.fence.GetCompletedValue(), a.value) {
            wait_or_poll_host_fence(&a.fence, a.value, a.event, "mapping new card memory");
        }
    }
    Ok(())
}

fn mapped_dispatch<E: Clone>(
    unlock: bool,
    batch: &MappedBatch<E>,
    flush: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    if unlock {
        batch.run(flush)
    } else {
        flush()?;
        Ok(true)
    }
}

/// Coalesced [`mapped`] stats (`flushes`, `coalesced`) when `VICTORY_RESIDENCY_UNLOCK=1`.
static MAPPED_BATCH_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
#[track_caller]
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static BATCH: MappedBatch<windows::core::Error> = MappedBatch::new();
    if !wait_resident() {
        return Ok(());
    }
    let site = std::panic::Location::caller();
    let started = std::time::Instant::now();
    let _sited = Sited(site, started, 1);
    // Diagnostics timeline only (inert in release): see `resident`.
    let _wall = crate::cpu_counts::wall::span("residency");
    let _span = crate::timeline::span("new card memory waited for until mapped");
    let unlock = residency_unlock() || resident_fast();
    let flushed = mapped_dispatch(unlock, &BATCH, || run_aside_mapped(device))?;
    if unlock {
        MAPPED_BATCH_STATS[usize::from(!flushed)].fetch_add(1, Ordering::Relaxed);
    }
    let us = started.elapsed().as_micros() as u64;
    let n = MAPPED[0].fetch_add(1, Ordering::Relaxed) + 1;
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        if unlock {
            tracing::info!(
                "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times ({} flushes, {} coalesced), {:.1} ms, the longest {:.1} ms",
                MAPPED_BATCH_STATS[0].load(Ordering::Relaxed),
                MAPPED_BATCH_STATS[1].load(Ordering::Relaxed),
                MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
                MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
            );
        } else {
            tracing::info!(
                "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
                MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
                MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
            );
        }
    }
    Ok(())
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[derive(Clone)]
struct SendPageable(ID3D12Pageable);
// SAFETY: D3D12 pageable COM interfaces are free-threaded.
unsafe impl Send for SendPageable {}

/// Coalesces concurrent [`resident`] / [`resident_batch`] calls into one
/// `ID3D12Device::MakeResident(N, &ptrs)` per wave (`VICTORY_RESIDENT_FAST=1`).
/// Preserves the strict synchronous happens-before guarantee: every caller's
/// pageables have completed `MakeResident` before `run` returns `Ok`.
struct ResidentBatch<T, E> {
    state: Mutex<ResidentBatchState<T, E>>,
    cv: std::sync::Condvar,
}

struct ResidentBatchState<T, E> {
    next_ticket: u64,
    running: bool,
    pending: Vec<(u64, Vec<T>)>,
    results: Vec<(u64, Result<(), E>)>,
}

impl<T: Clone + Send, E: Clone> ResidentBatch<T, E> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(ResidentBatchState {
                next_ticket: 1,
                running: false,
                pending: Vec::new(),
                results: Vec::new(),
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    /// Runs `make_batch` immediately if no wave is in flight, or joins the
    /// next wave while one is running. On multi-caller batch error, retries
    /// each caller's items individually so one bad allocation cannot fail
    /// peers. Returns `Ok((led, wave_callers))`.
    fn run(
        &self,
        items: Vec<T>,
        make_batch: impl Fn(&[T]) -> Result<(), E>,
    ) -> Result<(bool, usize), E> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let my_ticket = state.next_ticket;
        state.next_ticket += 1;
        state.pending.push((my_ticket, items));
        loop {
            if let Some(pos) = state.results.iter().position(|(t, _)| *t == my_ticket) {
                let (_, res) = state.results.swap_remove(pos);
                return res.map(|()| (false, 0));
            }
            if !state.running {
                state.running = true;
                let wave = std::mem::take(&mut state.pending);
                drop(state);

                let wave_callers = wave.len();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if wave.len() == 1 {
                        let res = make_batch(&wave[0].1);
                        vec![(wave[0].0, res)]
                    } else {
                        let total: usize = wave.iter().map(|(_, v)| v.len()).sum();
                        let mut flat = Vec::with_capacity(total);
                        for (_, v) in &wave {
                            flat.extend_from_slice(v);
                        }
                        if make_batch(&flat).is_ok() {
                            wave.iter().map(|(t, _)| (*t, Ok(()))).collect()
                        } else {
                            wave.iter().map(|(t, v)| (*t, make_batch(v))).collect()
                        }
                    }
                }));

                match outcome {
                    Ok(per_ticket) => {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.running = false;
                        let mut my_res = Ok(());
                        let mut found_mine = false;
                        for (ticket, res) in per_ticket {
                            if ticket == my_ticket {
                                my_res = res;
                                found_mine = true;
                            } else {
                                state.results.push((ticket, res));
                            }
                        }
                        if !found_mine
                            && let Some(pos) = state.results.iter().position(|(t, _)| *t == my_ticket)
                        {
                            my_res = state.results.swap_remove(pos).1;
                        }
                        self.cv.notify_all();
                        return my_res.map(|()| (true, wave_callers));
                    }
                    Err(payload) => {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.running = false;
                        for (ticket, v) in wave {
                            if ticket != my_ticket {
                                state.pending.push((ticket, v));
                            }
                        }
                        self.cv.notify_all();
                        std::panic::resume_unwind(payload);
                    }
                }
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// `[batches, cross_thread_coalesced, multi_object_saved]` when `VICTORY_RESIDENT_FAST=1`.
static RESIDENT_BATCH_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
static RESIDENT_BATCH_DEVICE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Makes all `objects` resident in one `MakeResident` call (coalescing across
/// concurrent threads when `VICTORY_RESIDENT_FAST=1`).
#[track_caller]
pub(crate) fn resident_batch(device: &ID3D12Device, objects: &[ID3D12Pageable]) -> windows::core::Result<()> {
    static BATCH: ResidentBatch<SendPageable, windows::core::Error> = ResidentBatch::new();
    if !wait_resident() || objects.is_empty() {
        return Ok(());
    }
    let site = std::panic::Location::caller();
    let started = std::time::Instant::now();
    let span = crate::timeline::span("MakeResident of new memory");
    crate::frame_trace::mark("resident.begin", objects.len() as u64, 0);
    let dev_raw = device.as_raw() as usize;
    let batch_dev = match RESIDENT_BATCH_DEVICE.compare_exchange(0, dev_raw, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => dev_raw,
        Err(existing) => existing,
    };
    let use_batch = resident_fast() && batch_dev == dev_raw;
    let made = if use_batch {
        let items: Vec<SendPageable> = objects.iter().cloned().map(SendPageable).collect();
        match BATCH.run(items, |batch| {
            let ptrs: Vec<Option<ID3D12Pageable>> = batch.iter().map(|p| Some(p.0.clone())).collect();
            let _wall = crate::cpu_counts::wall::span("MakeResident");
            // SAFETY: live heaps or resources of `device`.
            unsafe { device.MakeResident(&ptrs) }
        }) {
            Ok((led, callers)) => {
                if led {
                    RESIDENT_BATCH_STATS[0].fetch_add(1, Ordering::Relaxed);
                    if callers > 1 {
                        RESIDENT_BATCH_STATS[1].fetch_add((callers - 1) as u64, Ordering::Relaxed);
                    }
                }
                if objects.len() > 1 {
                    RESIDENT_BATCH_STATS[2].fetch_add((objects.len() - 1) as u64, Ordering::Relaxed);
                }
                Ok(())
            }
            Err(e) => Err(e),
        }
    } else {
        let ptrs: Vec<Option<ID3D12Pageable>> = objects.iter().cloned().map(Some).collect();
        let _wall = crate::cpu_counts::wall::span("MakeResident");
        // SAFETY: live heaps or resources of `device`.
        unsafe { device.MakeResident(&ptrs) }
    };
    crate::frame_trace::mark("resident.end", objects.len() as u64, 0);
    span.end();
    drop(Sited(site, started, 0));
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        if resident_fast() {
            tracing::info!(
                "new memory waited for (VICTORY_WAIT_RESIDENT=0: not; VICTORY_RESIDENT_FAST=1: {} batches, {} cross-thread coalesced, {} multi-object saved), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
                RESIDENT_BATCH_STATS[0].load(Ordering::Relaxed),
                RESIDENT_BATCH_STATS[1].load(Ordering::Relaxed),
                RESIDENT_BATCH_STATS[2].load(Ordering::Relaxed),
                RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
                RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
            );
        } else {
            tracing::info!(
                "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
                RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
                RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
            );
        }
    }
    made
}

/// New memory (made with [`not_resident`]) is resident when this returns.
#[track_caller]
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if resident_fast() {
        if !wait_resident() {
            return Ok(());
        }
        let object: ID3D12Pageable = object.cast()?;
        return resident_batch(device, &[object]);
    }
    if !wait_resident() {
        return Ok(());
    }
    let site = std::panic::Location::caller();
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // Diagnostics timeline only (inert in release): whose frame the ~200 calls a second hold up.
    let span = crate::timeline::span("MakeResident of new memory");
    // SAFETY: a live heap or resource of the device's.
    crate::frame_trace::mark("resident.begin", 0, 0);
    let made = { let _wall = crate::cpu_counts::wall::span("MakeResident"); unsafe { device.MakeResident(&[Some(object)]) } };
    crate::frame_trace::mark("resident.end", 0, 0);
    span.end();
    drop(Sited(site, started, 0));
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Whether memory of the card that shaders use every frame is made with the
/// highest residency priority (`VICTORY_RESIDENCY_HIGH=1`; off by default):
/// card buffers (card sides of title buffers and windows, unordered-access
/// buffers) and committed render targets, depth, and unordered-access
/// textures and their depth twins. Plain textures (and everything cut from a
/// pool block) keep the normal priority. When the card's budget runs short
/// the system moves memory into the PC's, and with this it moves plain
/// textures first. Upstream (`49dd441a`): same-settings runs step once into
/// frames 40% slower at 167-240 s and stay there, the card busy at low power,
/// as if something it reads every frame went to the PC's memory. Read once at
/// start-up: the priority is given when memory is made, so a mid-run flip
/// would only reach memory made after it.
fn residency_priority_from(explicit: Option<&str>, tight: bool) -> Option<D3D12_RESIDENCY_PRIORITY> {
    match explicit.map(str::trim) {
        Some("1") => Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM),
        Some("high") | Some("HIGH") => Some(D3D12_RESIDENCY_PRIORITY_HIGH),
        Some("0") => None,
        _ if tight => Some(D3D12_RESIDENCY_PRIORITY_HIGH),
        _ => None,
    }
}

fn residency_priority() -> Option<D3D12_RESIDENCY_PRIORITY> {
    static PRIORITY: OnceLock<Option<D3D12_RESIDENCY_PRIORITY>> = OnceLock::new();
    *PRIORITY.get_or_init(|| {
        residency_priority_from(std::env::var("VICTORY_RESIDENCY_HIGH").ok().as_deref(), crate::residency::vram_tight())
    })
}

/// Gives new card memory shaders use every frame elevated residency priority
/// (`VICTORY_RESIDENCY_HIGH=1` -> `MAXIMUM`, `VICTORY_RESIDENCY_HIGH=high` or
/// `VICTORY_VRAM_TIGHT=1` -> `HIGH`). One call per allocation, none per frame;
/// `object` is borrowed from its maker, so it is alive.
pub(crate) fn hot(device: &ID3D12Device, object: &impl Interface) {
    let Some(priority) = residency_priority() else {
        return;
    };
    let (Ok(device), Ok(object)) = (device.cast::<ID3D12Device1>(), object.cast::<ID3D12Pageable>()) else {
        return;
    };
    // SAFETY: a live heap or resource of the device's, one object and one priority.
    let set = unsafe { device.SetResidencyPriority(1, &Some(object), &priority) };
    let n = HOT[0].fetch_add(1, Ordering::Relaxed) + 1;
    if set.is_err() {
        HOT[1].fetch_add(1, Ordering::Relaxed);
    }
    if n == 1 || n.is_multiple_of(1000) {
        tracing::info!(
            priority = ?priority,
            "card memory shaders use every frame kept on the card before textures (VICTORY_RESIDENCY_HIGH / VICTORY_VRAM_TIGHT), since the start: {n} allocations, {} refused",
            HOT[1].load(Ordering::Relaxed)
        );
    }
}

/// Allocations [`hot`] gave the highest priority, and those the system refused.
static HOT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_RESIDENT_SITES=1` (default off, measurement only): [`resident`]
/// (0) and [`mapped`] (1) counted by the line that asked and the thread it
/// ran on, logged every ten seconds. Why: in the cell they run about 200
/// times a second standing and turning alike, 0.33 ms each standing and 0.7
/// in the turn (`hitch-hts0d`), and 32 s in 7.5 minutes of the owner's play
/// (`owner-play-0003`, the longest 840 ms): which memory is made that often,
/// and on whose time (perf squad, 30 Nov 2026).
struct Sited(&'static std::panic::Location<'static>, std::time::Instant, usize);

impl Drop for Sited {
    fn drop(&mut self) {
        type Key = (usize, &'static str, u32, String);
        static ON: OnceLock<bool> = OnceLock::new();
        static SITES: Mutex<Option<(std::time::Instant, std::collections::HashMap<Key, (u64, u64)>)>> = Mutex::new(None);
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_RESIDENT_SITES")) {
            return;
        }
        let us = self.1.elapsed().as_micros() as u64;
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let (since, map) = sites.get_or_insert_with(|| (std::time::Instant::now(), std::collections::HashMap::new()));
        let e = map.entry((self.2, self.0.file(), self.0.line(), thread)).or_default();
        e.0 += 1;
        e.1 += us;
        if since.elapsed() >= std::time::Duration::from_secs(10) {
            let mut all: Vec<_> = map.drain().collect();
            all.sort_unstable_by(|a, b| b.1.1.cmp(&a.1.1));
            let text = all
                .iter()
                .take(12)
                .map(|((kind, file, line, thread), (n, us))| {
                    let what = if *kind == 0 { "resident" } else { "mapped" };
                    format!("{what} {file}:{line} on {thread}: {n} times {:.1} ms", *us as f64 / 1000.0)
                })
                .collect::<Vec<_>>()
                .join("; ");
            tracing::info!(sites = %text, "new memory waited for in the last 10 s, by the line that asked (VICTORY_RESIDENT_SITES)");
            *since = std::time::Instant::now();
        }
    }
}

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

static REQUESTED_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
/// With [`sweep_off_thread`] the pass itself ([`sweep_pass`]) is only asked
/// for here, and runs on the sweep's thread ([`sweeper`]).
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    let mut requested = false;
    if crate::draw::sweep_on_full() && crate::draw::take_idle_reclaim_request() {
        if !(sweep_off_thread() && sweeper::ask(now_ms())) {
            crate::resource::let_go_idle();
            requested = true;
        }
        REQUESTED_SWEEPS.fetch_add(1, Ordering::Relaxed);
    }
    // Slot eviction chosen off this thread since the last sweep: carried out
    // here, at every submission's sweep (`VICTORY_SLOT_EVICT_ASIDE`).
    crate::resource::slot_evict_ready();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    let interval_ms = if now >= last + 500
        && now < last + 1000
        && sweep_off_thread()
        && crate::shadow::window_idle_pace_active()
    {
        500
    } else {
        1000
    };
    if now < last + interval_ms
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    if sweep_off_thread() && sweeper::ask(now) {
        return;
    }
    sweep_pass(now, requested);
}

/// Whether the whole sweep runs on its own background thread ([`sweeper`],
/// `VICTORY_SWEEP_OFF_THREAD=1`), except with `VICTORY_UPCOPY_CHECK=1`,
/// whose look needs the card at rest before the sweep.
fn sweep_off_thread() -> bool {
    sweeper::on() && !upcheck::on()
}

/// [`sweep`]'s once-a-second work: on the submitting thread when unset, or on
/// the sweep's thread ([`sweeper`]) where its steps yield between slices.
fn sweep_pass(now: u64, requested: bool) {
    use sweeper::slice;
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    send::report_pieces();
    let mut lists_trimmed = false;
    if crate::residency::pressured() {
        slice("the pressure trims");
        // (`VICTORY_IDLE_RECLAIM=1`; upstream's place, first.)
        if crate::list::idle_reclaim() {
            crate::list::trim_idle(now);
            lists_trimmed = true;
            slice("the pressure trims");
        }
        trim_spare_uploads();
        slice("the pressure trims");
        trim_spare_chunks();
        slice("the pressure trims");
        trim_spare_readbacks();
        // (Only with VICTORY_STAGING_OWN=1: the submissions' send spares
        // to their hot floor too, not with 8 GiB or more free, as the
        // spares above: review of 9e6d3e32, finding 1.)
        if crate::pool::staging_own() && !keeps_under_pressure() {
            slice("the pressure trims");
            send::trim();
        }
    }
    slice("the blocks' room");
    let memory = host().and_then(|h| h.video_memory());
    let room_ok = if crate::asked_for!("VICTORY_DETILE_TRIM_ON_PRESSURE") || crate::residency::vram_tight() {
        Some(crate::resource::room(memory))
    } else {
        None
    };
    if crate::asked_for!("VICTORY_DETILE_TRIM_ON_PRESSURE")
        && let Some(has_room) = room_ok
    {
        crate::texture::trim_spare_linear(has_room);
    }
    if crate::residency::vram_tight()
        && let Some(has_room) = room_ok
    {
        let room_line = memory.map_or(0, |[budget, ..]| crate::resource::room_line(budget));
        if crate::residency::vram_tight_pressure(memory, room_line, has_room) {
            const BATCH_TRIM_MAX_PER_SWEEP: usize = 8;
            let batch_freed = trim_batch_spares_capped(BATCH_SPARES_TIGHT, BATCH_TRIM_MAX_PER_SWEEP);
            slice("the blocks' room");
            let ahead_freed = if batch_freed < BATCH_TRIM_MAX_PER_SWEEP {
                crate::ahead::trim_card(64)
            } else {
                0
            };
            slice("the blocks' room");
            let steps_freed = if batch_freed + ahead_freed < 12 {
                card_steps::trim_pool(2)
            } else {
                0
            };
            slice("the blocks' room");
            if batch_freed + ahead_freed + steps_freed < 12 {
                crate::texture::trim_spare_linear(false);
                if !lists_trimmed {
                    slice("the blocks' room");
                    crate::list::trim_idle(now);
                }
            }
            if batch_freed > 0 || ahead_freed > 0 || steps_freed > 0 {
                static TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = TRIMS.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(64) {
                    tracing::info!(
                        trims = n,
                        batch_freed,
                        ahead_freed,
                        steps_freed,
                        "VRAM-tight transient pool trim (VICTORY_VRAM_TIGHT=1)"
                    );
                }
            }
        }
    }
    slice("the blocks' room");
    crate::pool::room(memory);
    slice("the blocks' room");
    crate::pipeline::trim_library();
    slice("the windows");
    crate::shadow::let_go_idle();
    slice("the staging buffers");
    crate::texture::let_go_idle();
    slice("the textures");
    if !requested {
        crate::resource::let_go_idle();
    }
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    if retire_batch_on() {
        batched_retirements().push(started, Retired::Any(Box::new(object)));
        return;
    }
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Any(Box::new(object))));
}

pub(crate) fn retire_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RETIRE_BATCH").is_some_and(|v| v == "1"))
}

fn batched_retirements() -> &'static retire_batch::Queue<Retired> {
    static QUEUE: OnceLock<retire_batch::Queue<Retired>> = OnceLock::new();
    QUEUE.get_or_init(retire_batch::Queue::new)
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    if crate::cpu_counts::enabled() { crate::cpu_counts::retirement_slots(1); }
    let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
    if retire_batch_on() {
        batched_retirements().push(started, Retired::Resource(object));
        if let Some(start) = start { crate::cpu_counts::retirement_publish(start); }
        return;
    }
    let mut queue = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let elapsed = start.map(|s| s.elapsed());
    queue.push_back((started, Retired::Resource(object)));
    drop(queue);
    if let Some(elapsed) = elapsed { crate::cpu_counts::retirement_lock(elapsed); }
}

/// [`retire_resource`] of several at once, under one lock: the card steps'
/// thousands of slots a frame, on eight threads, contended for it one by one.
pub(crate) fn retire_resources(objects: Vec<ID3D12Resource>) {
    if objects.is_empty() {
        return;
    }
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    let n = objects.len() as u64;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(n, Ordering::Relaxed);
        drop(objects);
        return;
    }
    RETIREMENTS[1].fetch_add(n, Ordering::Relaxed);
    if crate::cpu_counts::enabled() { crate::cpu_counts::retirement_slots(n); }
    let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
    if retire_batch_on() {
        let retired = if crate::descriptor::host::keep_ref_local_on() {
            Retired::Resources(objects)
        } else {
            Retired::Any(Box::new(objects))
        };
        batched_retirements().push(started, retired);
        if let Some(start) = start { crate::cpu_counts::retirement_publish(start); }
        return;
    }
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let elapsed = start.map(|s| s.elapsed());
    if crate::descriptor::host::keep_ref_local_on() {
        retired.push_back((started, Retired::Resources(objects)));
    } else {
        retired.extend(objects.into_iter().map(|object| (started, Retired::Resource(object))));
    }
    drop(retired);
    if let Some(elapsed) = elapsed { crate::cpu_counts::retirement_lock(elapsed); }
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Whether retired GPU resources are drained out-of-order (Darner PR #81
/// `412a0ec` by `ALeCs1080`) and dropped asynchronously on a background
/// `victory-bury` thread (Darner `BuryPool`) so `victory-relay` and
/// `victory-submit` never stall inside COM `Release()` of large hardware-RT
/// `BlasRefs` / evicted BLAS batches.
///
/// Defaults ON when `VICTORY_HW_RT=1` (disable with `VICTORY_HW_RT_BURY_ASYNC=0`);
/// when `VICTORY_HW_RT` is unset/0, defaults OFF (opt-in with `VICTORY_BURY_ASYNC=1`).
pub(crate) fn bury_async_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if let Some(v) = std::env::var_os("VICTORY_BURY_ASYNC") {
            return v != "0";
        }
        crate::hwrt::requested()
            && std::env::var_os("VICTORY_HW_RT_BURY_ASYNC").is_none_or(|v| v != "0")
    })
}

/// Background thread dropping finished retired GPU resources off
/// `victory-relay` and `victory-submit` (ported from Darner `f3840d7`).
struct BuryPool {
    queue: Mutex<std::collections::VecDeque<Vec<Retired>>>,
    ready: std::sync::Condvar,
}

fn bury_pool() -> Option<&'static BuryPool> {
    static POOL: OnceLock<Option<&'static BuryPool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static BuryPool = Box::leak(Box::new(BuryPool {
            queue: Mutex::new(std::collections::VecDeque::new()),
            ready: std::sync::Condvar::new(),
        }));
        std::thread::Builder::new()
            .name("victory-bury".into())
            .spawn(move || loop {
                let batch = {
                    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() {
                        q = pool.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    q.pop_front()
                };
                drop(batch);
            })
            .ok()
            .map(|_| pool)
    })
}

/// Hands `done` to `victory-bury` unless the pending queue has reached its
/// backpressure cap (`MAX_PENDING_BATCHES`), in which case it drops inline.
fn drop_retired_async(done: Vec<Retired>) {
    const MAX_PENDING_BATCHES: usize = 64;
    if done.is_empty() {
        return;
    }
    if let Some(pool) = bury_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < MAX_PENDING_BATCHES {
            q.push_back(done);
            pool.ready.notify_one();
            return;
        }
    }
    drop(done);
}

/// Takes what waited for submissions up to `finished` ([`bury_lag`]) out of
/// the retirement queue so the caller can drop it outside any lock.
fn take_ready_retired(finished: u64) -> Vec<Retired> {
    let finished = finished.saturating_sub(bury_lag());
    if bury_async_on() {
        if retire_batch_on() {
            return batched_retirements().ready_unordered(finished);
        }
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut ordered = false;
        let mut out = Vec::new();
        retire_batch::select_ready_deque(&mut retired, &mut ordered, finished, &mut out);
        return out;
    }
    if retire_batch_on() {
        return batched_retirements().ready(finished);
    }
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
    if n == 0 {
        return Vec::new();
    }
    retired.drain(..n).map(|(_, obj)| obj).collect()
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be (or released immediately
/// and dropped off-thread when [`bury_async_on`] is active).
fn bury(finished: u64) {
    let done = take_ready_retired(finished);
    if bury_async_on() {
        drop_retired_async(done);
    } else {
        drop(done);
    }
}

/// Bounded depth of the off-thread burial channel (`VICTORY_RELAY_HITCH_FIX=1`).
/// Deep enough to absorb multi-frame retirement/COM-destroy spikes without
/// backpressuring `victory-relay` while still bounding delayed resource release.
const BURY_QUEUE_CAP: usize = 64;

/// Non-title-visible cleanup handed off from [`Host::relay_land`] AFTER
/// `LINE_LANDED.notify_all()` under `VICTORY_RELAY_HITCH_FIX=1`.
struct BuryWork {
    last: u64,
    excess_sends: Vec<send::Memory>,
    own_deferreds: Vec<Deferred>,
    lists_to_release: Vec<(Vec<crate::list::Detached>, Vec<usize>, u64)>,
    #[cfg(test)]
    on_done: Option<Box<dyn FnOnce() + Send>>,
}

// SAFETY: D3D12 resources, detached lists and deferred step buffers are
// free-threaded and owned exclusively by this packet once handed off after
// the GPU submission has completed and landed.
unsafe impl Send for BuryWork {}

/// Releases dynamic descriptor tables & scratch chunks for landed lists and
/// wakes `late_helper` so `HostList` pools never starve behind COM teardowns.
fn release_landed_lists(lists_to_release: Vec<(Vec<crate::list::Detached>, Vec<usize>, u64)>) {
    if lists_to_release.is_empty() {
        return;
    }
    let fence = host().map(|h| &h.fence);
    let mut landed = Vec::with_capacity(lists_to_release.len());
    for (mut lists, order, flight_fence) in lists_to_release {
        for detached in &mut lists {
            detached.release_tables();
            if let Some(f) = fence {
                detached.release_scratch(f, flight_fence);
            }
        }
        landed.push((lists, order));
    }
    {
        let mut line = line();
        line.landed.extend(landed);
        line.poke = true;
    }
    LINE_MOVED.notify_one();
}

fn run_bury_work(work: BuryWork) {
    let BuryWork {
        last,
        excess_sends,
        own_deferreds,
        lists_to_release,
        #[cfg(test)]
        on_done,
    } = work;
    release_landed_lists(lists_to_release);
    drop(excess_sends);
    drop(own_deferreds);
    if last > 0 {
        bury(last);
    }
    #[cfg(test)]
    if let Some(done) = on_done {
        done();
    }
}

fn bury_worker(rx: std::sync::mpsc::Receiver<BuryWork>) {
    crate::cores::keep_off_the_frames_cores("victory-bury");
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
        };
        // Normal priority (while still pinned off frame-critical cores) prevents
        // 12 list workers or Windows Defender from starving `victory-bury` until
        // its bounded channel blocks `victory-relay` inside `land.rest`.
        // SAFETY: sets only this background burial thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
    }
    const DROP_SLICE: usize = 8;
    const MAX_PENDING_DROPS: usize = 512;
    let mut pending_sends: std::collections::VecDeque<send::Memory> = std::collections::VecDeque::new();
    let mut pending_deferreds: std::collections::VecDeque<Deferred> = std::collections::VecDeque::new();
    let mut pending_retired: std::collections::VecDeque<Retired> = std::collections::VecDeque::new();
    let mut max_last = 0u64;
    let mut channel_open = true;

    let absorb = |work: BuryWork,
                  pending_sends: &mut std::collections::VecDeque<send::Memory>,
                  pending_deferreds: &mut std::collections::VecDeque<Deferred>,
                  max_last: &mut u64| {
        let BuryWork {
            last,
            excess_sends,
            own_deferreds,
            lists_to_release,
            #[cfg(test)]
            on_done,
        } = work;
        release_landed_lists(lists_to_release);
        pending_sends.extend(excess_sends);
        pending_deferreds.extend(own_deferreds);
        *max_last = (*max_last).max(last);
        #[cfg(test)]
        if let Some(done) = on_done {
            done();
        }
    };

    loop {
        let has_pending = !pending_sends.is_empty()
            || !pending_deferreds.is_empty()
            || !pending_retired.is_empty()
            || max_last > 0;
        if !has_pending {
            if !channel_open {
                break;
            }
            match rx.recv() {
                Ok(work) => absorb(work, &mut pending_sends, &mut pending_deferreds, &mut max_last),
                Err(_) => break,
            }
        }
        // Drain every already-queued packet BEFORE slow COM teardowns so the
        // channel stays empty (`victory-relay` never blocks) and landed lists
        // recycle to `late_helper` with sub-millisecond latency.
        while channel_open {
            match rx.try_recv() {
                Ok(work) => absorb(work, &mut pending_sends, &mut pending_deferreds, &mut max_last),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    channel_open = false;
                    break;
                }
            }
        }
        if max_last > 0 && pending_retired.len() < MAX_PENDING_DROPS {
            let last = std::mem::replace(&mut max_last, 0);
            pending_retired.extend(take_ready_retired(last));
        }
        let urgent_drain = crate::residency::critical_commit()
            || pending_sends.len() + pending_deferreds.len() + pending_retired.len() >= MAX_PENDING_DROPS;
        let budget = if urgent_drain { usize::MAX } else { DROP_SLICE };
        let mut dropped = 0usize;
        while dropped < budget {
            if let Some(item) = pending_sends.pop_front() {
                drop(item);
                dropped += 1;
            } else if let Some(item) = pending_deferreds.pop_front() {
                drop(item);
                dropped += 1;
            } else if let Some(item) = pending_retired.pop_front() {
                drop(item);
                dropped += 1;
            } else {
                break;
            }
        }
    }
}

fn bury_sender() -> Option<&'static std::sync::mpsc::SyncSender<BuryWork>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<BuryWork>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<BuryWork>(BURY_QUEUE_CAP);
        match std::thread::Builder::new()
            .name("victory-bury".into())
            .spawn(move || bury_worker(rx))
        {
            Ok(_) => Some(tx),
            Err(e) => {
                tracing::warn!(error = %e, "could not start victory-bury thread; burying inline");
                None
            }
        }
    })
    .as_ref()
}

fn enqueue_bury(work: BuryWork) {
    if let Some(tx) = bury_sender() {
        if let Err(std::sync::mpsc::SendError(returned)) = tx.send(work) {
            run_bury_work(returned);
        }
    } else {
        run_bury_work(work);
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    stall::removed();
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if let Some(h) = host_made() {
        let data = h.removal_data(&[]);
        if !data.is_empty() {
            tracing::error!("device-removed data{data}");
        } else if dred_any() {
            tracing::error!("device-removed data; none");
        }
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        if let Err(e) = unsafe { wait_host_fence(&clock.fence, target, event, "card clock") } {
            tracing::warn!(error = %e, target, "could not register the card clock event; stopping the clock observer");
            // SAFETY: the observer owns the event and is exiting.
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(event) };
            return;
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = long_frames::CLOCK.drain(&CARD_CLOCK_US, long_frames::enabled()).map(|us| us as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host_made() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            let code = e.code().0 as u32;
            let name = long_frames::device_removed_reason_name(code);
            text.push_str(&format!("; device removed: {name} ({code:#010X}): {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; set VICTORY_D3D12_DRED=light (or diagnostics VICTORY_D3D12_DEBUG=1) for GPU breadcrumbs",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
#[cfg(feature = "diagnostics")]
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
/// The most of the card's memory taken as this process's budget, in bytes, whatever the system
/// gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least; not given: the system's budget). The
/// texture queue's line, the card copies of title buffers and what is kept for render targets
/// are all sized from the budget, so a smaller one leaves the rest of the card to other
/// programs, and keeps a card with little memory from being filled to the point where the
/// system moves its memory into the PC's.
fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.max(2048);
        tracing::info!(mb, "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// The host if it has been made (never makes it).
pub(crate) fn host_made() -> Option<&'static Host> {
    HOST.get().and_then(|h| h.as_ref())
}

pub(crate) fn host() -> Option<&'static Host> {
    let host = HOST
        .get_or_init(|| match create() {
            Ok(host) => {
                if !crate::list::thin::wanted() {
                    affinity::log_startup_topology(0);
                }
                last_file::start();
                Some(host)
            }
            Err(e) => {
                tracing::warn!(error = %format_args!("{e:#}"), "no host D3D12 device; command lists will not run");
                None
            }
        })
        .as_ref();
    if let Some(host) = host {
        long_frames::log_startup_header(host);
    }
    host
}

fn create() -> anyhow::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter().context("selecting the WARP adapter")?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .context("D3D12CreateDevice(WARP, FL 12_0, ID3D12Device)")?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            // The discrete high-performance card (or the one VICTORY_ADAPTER names),
            // never an integrated GPU when a discrete card is present, while preserving
            // the monitor preference across multiple discrete GPUs.
            if let Some((adapter, name, own)) = adapter::hardware_adapter()
                && D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .inspect_err(|e| tracing::warn!(adapter = %name, error = %e, "D3D12CreateDevice(selected adapter, FL 12_0, ID3D12Device) failed"))
                    .is_ok()
            {
                tracing::info!(adapter = %name, own_memory_mb = own >> 20, "host device on the card the monitor is on, else the one with the most memory of its own (VICTORY_ADAPTER names another)");
            }
            if device.is_none() {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .context("D3D12CreateDevice(default adapter, FL 12_0, ID3D12Device)")?;
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device
            .ok_or_else(windows::core::Error::empty)
            .context("D3D12CreateDevice returned an empty device")?;
        require_direct_heaps(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // Before anything else has a static sampler (`pipeline::samplers`): the
        // first thing made with the device, in the run as in the tools. Made
        // after Streamline had the device (DLSS loaded, in the run only), the
        // run drew a white-painted material black with the pipelines `victory
        // warm` had compiled (launcher run rel4, 2026-11-27).
        crate::pipeline::samplers::prime(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // Every translated shader is SM 6.6: below it each pipeline is refused (E_INVALIDARG),
        // and the title falls over within seconds (Windows 10's own D3D12, 2026-11-27).
        match crate::streamline::device_shader_model(&device) {
            Some(sm) if sm >= crate::streamline::SHADER_MODEL_NEEDED => {
                let runtime = crate::streamline::d3d12_core_path().map(|p| p.display().to_string());
                tracing::info!(model = %format!("{}.{}", sm.0, sm.1), ?runtime, "host shader model");
            }
            sm => tracing::error!(
                model = %sm.map_or("unknown".to_owned(), |sm| format!("{}.{}", sm.0, sm.1)),
                "host shader model below 6.6: no translated shader can run here. On Windows 10, \
                 `victory play` fetches Microsoft's newer Direct3D 12 runtime (D3D12\\D3D12Core.dll \
                 beside victory.exe); otherwise update the graphics driver"
            ),
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for frame
        // generation (`VICTORY_FRAMEGEN`) the direct queue is made through
        // its device proxy.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .context("CreateCommandQueue(DIRECT)")?,
        };
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .context("CreateFence")?;
        let event = CreateEventW(None, false, false, None).context("CreateEventW")?;
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(RTV)")?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(DSV)")?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        tracing::info!("host D3D12 device ready");
        crate::upload::reserve_early();
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(Presentation::default()),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            relay_copying: OnceLock::new(),
            zero_pad_256: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// Minimal D3D12 device opened only to probe host shader capabilities
/// (`WaveLaneCountMax`, RDNA detection, view-heap limit) for `victory shader-key`:
/// skips command queues, fences, Streamline, static-sampler priming, early upload
/// reservations, background threads, and the SM 6.6 hard-exit check.
pub(crate) fn create_probe_device() -> Option<ID3D12Device> {
    // SAFETY: plain D3D12 device creation and feature query on the selected adapter.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            if let Ok(adapter) = warp_adapter() {
                let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device);
            }
        } else {
            if let Some((adapter, _, _)) = adapter::hardware_adapter() {
                let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device);
            }
            if device.is_none() {
                let _ = D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device);
            }
        }
        let device = device?;
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o1).cast(),
                size_of_val(&o1) as u32,
            )
            .is_ok()
        {
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(
                amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64,
            );
        }
        Some(device)
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 8;
const BATCH_BYTES: u64 = (BATCHES * crate::indirect::batch::JOBS * crate::indirect::batch::SLOT) as u64;
const BATCH_SPARES_KEPT: usize = 512;
const BATCH_SPARES_TIGHT: usize = 64;
static BATCH_SPARES: Mutex<Vec<BatchBuffer>> = Mutex::new(Vec::new());
static BATCH_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BATCH_REUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn indirect_pool_from(explicit: Option<&str>, tight: bool) -> bool {
    match explicit.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => tight,
    }
}

fn indirect_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        indirect_pool_from(std::env::var("VICTORY_INDIRECT_POOL").ok().as_deref(), crate::residency::vram_tight())
    })
}

#[cfg(test)]
fn trim_batch_spares_vec<T>(spares: &mut Vec<T>, keep: usize) -> Vec<T> {
    if spares.len() <= keep {
        return Vec::new();
    }
    spares.split_off(keep)
}

fn trim_batch_spares_vec_capped<T>(spares: &mut Vec<T>, keep: usize, max_drop: usize) -> Vec<T> {
    let over = spares.len().saturating_sub(keep);
    let drop_n = over.min(max_drop);
    if drop_n == 0 {
        return Vec::new();
    }
    spares.split_off(spares.len() - drop_n)
}

fn trim_batch_spares_capped(keep: usize, max_drop: usize) -> usize {
    let excess = {
        let mut spares = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        trim_batch_spares_vec_capped(&mut spares, keep, max_drop)
    };
    let n = excess.len();
    sweeper::drop_paced("the blocks' room", excess, 2);
    n
}

#[cfg(test)]
#[test]
fn trim_batch_spares_vec_capped_enforces_per_sweep_limit() {
    let mut spares: Vec<u32> = (0..100).collect();
    let d1 = trim_batch_spares_vec_capped(&mut spares, 64, 8);
    assert_eq!(d1.len(), 8);
    assert_eq!(spares.len(), 92);
    let d2 = trim_batch_spares_vec_capped(&mut spares, 64, 8);
    assert_eq!(d2.len(), 8);
    assert_eq!(spares.len(), 84);
    let d3 = trim_batch_spares_vec_capped(&mut spares, 84, 8);
    assert!(d3.is_empty());
}

// One owner for the lifetime of a batch allocation, including retirement.
struct BatchBuffer(ID3D12Resource);

impl Drop for BatchBuffer {
    fn drop(&mut self) {
        BATCH_LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

fn keep_batch_spares<T>(spares: &mut Vec<T>, mut given: Vec<T>) -> Vec<T> {
    let room = BATCH_SPARES_KEPT.saturating_sub(spares.len());
    let excess = given.split_off(room.min(given.len()));
    spares.append(&mut given);
    excess
}

fn batch_memory_line() {
    let spares = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner());
    let pooled = spares.len() as u64;
    let live = BATCH_LIVE.load(Ordering::Relaxed);
    drop(spares);
    let mib = |n: u64| (n * BATCH_BYTES) as f64 / 1048576.0;
    tracing::info!(live, pooled, live_mib = mib(live), pooled_mib = mib(pooled),
        reuses = BATCH_REUSES.load(Ordering::Relaxed), "indirect batch buffers (logical size, pooled included in live)");
}

/// Pre-collapsed per-shadow refresh spans `(shadow, min_from, max_to)` built
/// once in [`HostList::close`] on recording workers (`VICTORY_WATCH_ASK_FAST=1`).
#[derive(Default)]
struct RefreshSpans {
    ready: bool,
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

thread_local! {
    /// Reused per-recording-worker map for [`collapse_refresh_spans`].
    static LIST_SPAN_MAP: std::cell::RefCell<ByCopy<usize>> = std::cell::RefCell::new(ByCopy::default());
}

/// Collapses all `Step::Refresh` entries in `steps` into one `(shadow, min_from, max_to)`
/// per distinct `Shadow` using a reused TLS map.
fn collapse_refresh_spans(
    steps: &[Step],
    out: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) {
    out.clear();
    if steps.is_empty() {
        return;
    }
    LIST_SPAN_MAP.with(|cell| {
        let mut at_map = cell.borrow_mut();
        at_map.clear();
        let mut last = (0usize, 0usize);
        for step in steps {
            let Step::Refresh(shadow, address, len) = step else {
                continue;
            };
            let (from, to) = (*address, *address + *len);
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if last.0 == key && key != 0 {
                let span = &mut out[last.1];
                span.1 = span.1.min(from);
                span.2 = span.2.max(to);
            } else {
                let idx = match at_map.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        let idx = *e.get();
                        let span = &mut out[idx];
                        span.1 = span.1.min(from);
                        span.2 = span.2.max(to);
                        idx
                    }
                    std::collections::hash_map::Entry::Vacant(place) => {
                        let idx = out.len();
                        place.insert(idx);
                        out.push((shadow.clone(), from, to));
                        idx
                    }
                };
                last = (key, idx);
            }
        }
        if at_map.capacity() > 1024 {
            at_map.clear();
            at_map.shrink_to(256);
        }
    });
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    trace_draws: std::sync::atomic::AtomicU64,
    pub(crate) quiet_waits: quiet::QuietWaits,
    /// Its command allocator and when it was made ([`now_ms`]): with
    /// [`allocator_trim`] a reset now and then takes a new one, and the old
    /// one, which keeps the most memory its list ever recorded into it, goes.
    allocator: Mutex<(ID3D12CommandAllocator, u64)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Pre-collapsed per-shadow refresh spans built at close (`VICTORY_WATCH_ASK_FAST=1`).
    refresh_spans: Mutex<RefreshSpans>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Lock-free fast guard for [`HostList::twins_written`]: true only while
    /// at least one entry in `twins` has `writing == true`.
    has_writing_twins: std::sync::atomic::AtomicBool,
    /// For `crate::texture::alias` (`VICTORY_ALIAS_REFRESH_CHECKED`): moves
    /// into a write state in this list, by host copy, and the count each
    /// alias view was last brought up to date at, by view. Taken under no
    /// other lock and with none held.
    alias_writes: Mutex<AliasWrites>,
    /// Set once `deferred.prelude_uploads` is non-empty so `prelude_uploads`
    /// skips locking `deferred` on lists with none.
    has_prelude_uploads: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one: taken
    /// from [`PRELUDES`] when a submission of the list first needs one, given
    /// back when the list is reset (every submission of it has run).
    /// With it, when its allocator was made ([`allocator_trim`]).
    prelude: Mutex<Option<(Prelude, u64)>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps:
    /// a buffer of its own, or with [`budget_pack`] a slot of a shared one.
    budget: OnceLock<Option<Budget>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Lock-free fast-path cache for [`HostList::budget`] (`VICTORY_INDIRECT_HEAP_FAST=1`):
    /// avoids locking `deferred` and calling `GetGPUVirtualAddress()` on every
    /// batch after the first in a recording.
    budget_zeroed_fast: std::sync::atomic::AtomicBool,
    budget_gpu_fast: std::sync::atomic::AtomicU64,
    /// Lock-free mirror of `deferred.indirect_readable` (`VICTORY_INDIRECT_HEAP_FAST=1`).
    indirect_readable_fast: std::sync::atomic::AtomicUsize,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<BatchBuffer>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// Another number each time this host list begins a new recording (on
    /// creation and in [`HostList::reset`]); unlike `epoch`, it does not
    /// advance mid-recording when textures transition or buffers refresh.
    recording_epoch: std::sync::atomic::AtomicU64,
    /// Bumped ONLY when an already-tracked texture leaves `RENDER_TARGET` (0x4),
    /// `DEPTH_WRITE` (0x10), or `DEPTH_READ` (0x20) in [`HostList::transition`]
    /// or in [`HostList::reset`], used by `VICTORY_STATE_SYNC_FIX` to validate
    /// `draw::State`'s cached RT/DSV sync state without false invalidations on
    /// `Entry::Vacant` SRV binds or SRV<->UAV transitions.
    state_epoch: std::sync::atomic::AtomicU64,
    /// The title calls that may record into the list ([`HostList::title_call`]).
    title_calls: std::sync::atomic::AtomicU64,
    /// The run of indirect executions the list's last one belongs to
    /// ([`crate::indirect::merge`]), and its execution if it is held back.
    indirect_run: Mutex<Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>>,
    /// Whether an execution is held back.
    holding: std::sync::atomic::AtomicBool,
    /// Whether this recording has any `Step::Placed` copy (`place::HostList::place_constant`).
    has_placed: std::sync::atomic::AtomicBool,
    /// `VICTORY_CLAMP_AHEAD=1`: set once this recording issues any GPU command
    /// that can modify a buffer or charge `card_budget` inline.
    buffer_written: std::sync::atomic::AtomicBool,
    /// The upscaling (`crate::streamline`) recorded in the list, noted for
    /// the present after its submission; 0 for none.
    upscale: std::sync::atomic::AtomicU64,
    /// The copy of the colour without the interface (`crate::streamline`)
    /// recorded in the list, noted likewise; 0 for none.
    hudless: std::sync::atomic::AtomicU64,
    /// Left open and empty, as made or reset, for the title's next reset
    /// ([`HostList::leave_open`]): that reset finds nothing to undo. The
    /// list's title calls and epoch then, each plus one (0: not left open).
    left_open: [std::sync::atomic::AtomicU64; 2],
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// With `VICTORY_CARD_TIMES=1`: the stamps where the kind of work
    /// recorded changes ([`card_times`]), until the reset after its run.
    card_times: Mutex<card_times::Stamps>,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// A pooled command allocator + list holding hoisted pre-write indirect clamps
/// for one hoist group (`VICTORY_CLAMP_AHEAD=1`). Returned to [`PRELUDES`] on
/// `Drop` (once the flight's GPU fence has completed). Distinct from
/// `HostList::prelude` so repeated list pointers (`[A, B, A]`) each receive
/// their own live command list and allocator.
struct HoistList(Option<(Prelude, u64)>);

impl Drop for HoistList {
    fn drop(&mut self) {
        let Some(prelude) = self.0.take() else {
            return;
        };
        if !prelude_pool() {
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Summary of one `HostList` in `runs` for [`plan_hoist_groups`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct HoistListInfo {
    pub(crate) ptr: usize,
    pub(crate) has_hoisted: bool,
    pub(crate) writes_buffer: bool,
    pub(crate) has_detiles: bool,
}

/// Partitions `lists` into maximal contiguous hoist groups (`start..end`)
/// containing at least one hoisted clamp:
/// - Never crosses a `parts` (`ExecuteCommandLists`) cut boundary.
/// - Never includes the same `HostList` pointer twice in one group (safe for
///   repeated `[A, B, A]` submissions).
/// - A list with `writes_buffer || has_detiles` may end the current group (its
///   own pre-write clamps ran before its buffer writes) and closes the group so
///   later lists never hoist across its writes.
pub(crate) fn plan_hoist_groups(
    lists: &[HoistListInfo],
    parts: &[usize],
) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let mut start = 0usize;
    let mut has_any = false;
    let mut seen: Vec<usize> = Vec::new();
    let emit = |groups: &mut Vec<std::ops::Range<usize>>, start: usize, mut end: usize| {
        while end > start && !lists[end - 1].has_hoisted {
            end -= 1;
        }
        if start < end {
            groups.push(start..end);
        }
    };
    for (i, info) in lists.iter().enumerate() {
        if !has_any && !info.has_hoisted {
            start = i + 1;
            seen.clear();
            continue;
        }
        let is_cut = i > start && parts.contains(&i);
        let is_dup = i > start && seen.contains(&info.ptr);
        if is_cut || is_dup {
            if has_any {
                emit(&mut groups, start, i);
            }
            if info.has_hoisted {
                start = i;
                has_any = true;
                seen.clear();
            } else {
                start = i + 1;
                has_any = false;
                seen.clear();
                continue;
            }
        }
        seen.push(info.ptr);
        if info.has_hoisted {
            has_any = true;
        }
        if info.writes_buffer || info.has_detiles {
            if has_any {
                emit(&mut groups, start, i + 1);
            }
            start = i + 1;
            has_any = false;
            seen.clear();
        }
    }
    if has_any && start < lists.len() {
        emit(&mut groups, start, lists.len());
    }
    groups
}

/// Preludes no list holds. Each host list kept its own from its first
/// submission that needed one until the list went: 1,140 alive in a
/// 25-minute run (leak3), beside 1,526 lists, each pair of an allocator and
/// a list costing the driver about 2.9 MB of the PC's memory at creation. A
/// prelude is used only while its list's submission runs, so a list takes
/// one then and gives it back at its reset; the lists in the air hold
/// theirs. `VICTORY_PRELUDE_POOL=0`: each list keeps its own, as before.
/// (Each with when its allocator was made, for [`allocator_trim`].)
static PRELUDES: Mutex<Vec<(Prelude, u64)>> = Mutex::new(Vec::new());

impl Drop for HostList {
    fn drop(&mut self) {
        if card_times::on() {
            self.card_times.get_mut().unwrap_or_else(|e| e.into_inner()).done();
        }
        if self.prelude.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The most preludes [`PRELUDES`] keeps.
const PRELUDES_KEPT: usize = 256;

fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the new host list each of the title's lists gets when it is
/// submitted is left open for the title's next reset ([`HostList::leave_open`];
/// `VICTORY_FRESH_OPEN=0`: closed at once and reset again, as before). What
/// runs on the card is the same: those lists are empty either way.
fn fresh_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRESH_OPEN").is_none_or(|v| v != "0"))
}

/// Since the last frame line: host lists left open ([`fresh_open`]), the
/// title's resets that found one so and did nothing to it, and those closed
/// after all (submitted again without a reset, or recorded into before it).
static FRESH_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`FRESH_OPEN`], for the frame-rate line.
fn fresh_open_line(frames: f64) {
    let [open, kept, closed] = [0, 1, 2].map(|i| FRESH_OPEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if open + kept + closed > 0.0 {
        tracing::info!(
            "new host lists for the title's lists left open per frame (VICTORY_FRESH_OPEN=0: closed at once): {open:.1}, \
             {kept:.1} resets of the title found them so and had nothing to undo, {closed:.2} closed after all"
        );
    }
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

// Allocator trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 13 and 17.

/// Whether host command allocators are taken anew now and then
/// (`VICTORY_ALLOCATOR_TRIM=1`; off by default), and after how many
/// seconds. A D3D12 command allocator never gives back the memory of the
/// most its list ever recorded into it: a list that once took a loading
/// frame's commands keeps that for the run, and upstream 1,600 of them
/// (host lists and their preludes) held about 2.3 GB of private memory
/// beside the card's own. With the switch a list's reset (and a prelude's,
/// before it records again: the only moments its allocator holds nothing
/// that runs) takes a new allocator when the one it has is
/// `VICTORY_ALLOCATOR_TRIM_S` seconds old (30, 5 to 3600), and the old one
/// goes behind the submissions still running ([`retire`]). Idle pooled
/// lists not taken for that long go too (`crate::list`), and every ten
/// seconds the spare scratch chunks nobody took all that while
/// ([`Spare::trim`]). A title list executed again without a reset keeps
/// its allocator: only resets swap.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM").is_some_and(|v| v == "1").then(|| {
            std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30u64)
                .clamp(5, 3600)
        })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Minimum spacing (ms) between command-allocator replacements under
/// `VICTORY_ALLOCATOR_TRIM=1` so ~200 allocators created together at startup
/// rotate smoothly (~6-7/sec) instead of firing in a synchronized thundering
/// herd every `VICTORY_ALLOCATOR_TRIM_S` seconds.
const ALLOCATOR_REFRESH_PACE_MS: u64 = 150;

fn try_claim_refresh_slot(next_allowed: &std::sync::atomic::AtomicU64, now: u64, pace_ms: u64) -> bool {
    let mut cur = next_allowed.load(Ordering::Relaxed);
    loop {
        if now < cur {
            return false;
        }
        match next_allowed.compare_exchange_weak(
            cur,
            now.saturating_add(pace_ms),
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough (paced globally via [`ALLOCATOR_REFRESH_PACE_MS`]
/// to prevent synchronized storms), and the old one is retired. Whether it was
/// (the new one needs no reset). To be called only where the allocator's
/// last commands have run. Without the switch: nothing, false.
fn allocator_refresh(allocator: &mut ID3D12CommandAllocator, made: &mut u64, count: &std::sync::atomic::AtomicU64) -> bool {
    static NEXT_REFRESH_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let now = now_ms();
    if now.saturating_sub(*made) < secs * 1000 {
        return false;
    }
    if !try_claim_refresh_slot(&NEXT_REFRESH_MS, now, ALLOCATOR_REFRESH_PACE_MS) {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            *made = now;
            false
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether DRED (page faults, breadcrumbs) is kept on for diagnostics/naming.
pub(crate) fn dred_kept() -> (bool, bool) {
    (dred_any(), dred_on() || dred_light())
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

// Indirect budgets packed: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
// GPL-3.0), patch 23.

/// Whether host lists' indirect-work budgets in memory the CPU maps share
/// buffers (`VICTORY_BUDGET_PACK=1`; off by default). Those words are 256
/// bytes, and each list made a shared buffer of its own for them: a
/// committed buffer takes 64 KiB, and 602 of them held 37 MB in the first
/// area upstream. With the switch a list's mapped budget is a 256-byte slot
/// of a 64 KiB buffer of [`BUDGET_SLABS`], zeroed when taken, given back
/// behind the submissions running when its list goes ([`retire`]).
///
/// Only the mapped words are packed. Shaders reach them through their
/// address (a root view: no barrier names the buffer), and with the card's
/// copy ([`card_budget`], on by default) the list only copies its notes
/// into them at its end, with the buffer promoted from common as every
/// buffer is, never moved between states by a barrier of ours. The card's
/// copy is moved between states by the list's own barriers, so it stays a
/// buffer of its own: other lists sharing it would see those barriers.
fn budget_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUDGET_PACK").is_some_and(|v| v == "1"))
}

/// The bytes of one budget, and of one buffer of [`BUDGET_SLABS`].
const BUDGET_SLOT: u64 = 256;
const BUDGET_SLAB: u64 = 64 << 10;

/// The packed budgets' buffers (buffer, mapping), and the free slots
/// (buffer by its place, offset), taken from the end.
#[allow(clippy::type_complexity)]
static BUDGET_SLABS: Mutex<(Vec<(ID3D12Resource, usize)>, Vec<(usize, u64)>)> = Mutex::new((Vec::new(), Vec::new()));

/// A host list's indirect-work budget in memory the CPU maps: a buffer of
/// its own (as without [`budget_pack`]), or a slot of a shared one.
enum Budget {
    Own(ID3D12Resource, usize),
    Packed(BudgetSlot),
}

/// A slot of [`BUDGET_SLABS`]: its buffer (held, for the copy of the
/// card's notes into it), where in it, and the slot's mapped address. Given
/// back when dropped, behind the submissions running then.
struct BudgetSlot {
    buffer: ID3D12Resource,
    slab: usize,
    offset: u64,
    data: usize,
}

/// Gives a slot back when dropped ([`retire`] drops it once the
/// submissions running at its list's end have finished).
struct BudgetFree(usize, u64);

impl Drop for BudgetFree {
    fn drop(&mut self) {
        BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner()).1.push((self.0, self.1));
    }
}

impl Drop for BudgetSlot {
    fn drop(&mut self) {
        retire(BudgetFree(self.slab, self.offset));
    }
}

impl Budget {
    fn new() -> Option<Budget> {
        if !budget_pack() {
            let (b, d) = host()?.shared_buffer(BUDGET_SLOT)?;
            return Some(Budget::Own(b, d as usize));
        }
        let mut slabs = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.1.is_empty() {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLAB)?;
            name(&buffer, || "indirect budgets".into());
            let at = slabs.0.len();
            slabs.0.push((buffer, data as usize));
            // Taken from the end: the buffer's first slot first.
            slabs.1.extend((0..BUDGET_SLAB / BUDGET_SLOT).rev().map(|k| (at, k * BUDGET_SLOT)));
        }
        let (slab, offset) = slabs.1.pop()?;
        let (buffer, data) = &slabs.0[slab];
        let (buffer, data) = (buffer.clone(), data + offset as usize);
        drop(slabs);
        // A slot given back holds its last list's words: zeroed, as a new
        // buffer is.
        // SAFETY: the slot's 256 mapped bytes, ours alone now (its last
        // list's submissions have run).
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, BUDGET_SLOT as usize) };
        Some(Budget::Packed(BudgetSlot { buffer, slab, offset, data }))
    }

    /// The mapped address of the budget's first word.
    fn data(&self) -> usize {
        match self {
            Budget::Own(_, data) => *data,
            Budget::Packed(slot) => slot.data,
        }
    }

    /// The buffer that holds the budget, and where in it.
    fn place(&self) -> (&ID3D12Resource, u64) {
        match self {
            Budget::Own(buffer, _) => (buffer, 0),
            Budget::Packed(slot) => (&slot.buffer, slot.offset),
        }
    }
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping, and its cached GPU virtual address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Whether a list gives its scratch chunks back when its submission lands
/// ([`HostList::release_scratch`]) rather than at its reset, after the bury
/// lag (16 or 64 submissions, [`bury_lag`]). Off by default;
/// `VICTORY_SCRATCH_AT_LANDING=1`: on. Only with shared chunks
/// ([`scratch_pool`]). Upstream's 4ad8b9b4 (on there by default), measured
/// in its memory bench with `VICTORY_RELAY=2 VICTORY_RELAY_COPY=1`: private
/// bytes 591.3 -> 466.6 MB, scratch of landed lists 130.5 -> 0 MB; not yet
/// measured on this base. What it gave back: [`SCRATCH_AT_LANDING`].
fn scratch_at_landing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_AT_LANDING").is_some_and(|v| v == "1"))
}

/// With [`scratch_at_landing`]: the chunks and bytes landed lists gave to
/// the spare pool before their reset, since the start, and the chunks and
/// bytes the pool had no room for (kept by their list until its reset, as
/// before). Only grows.
pub(crate) static SCRATCH_AT_LANDING: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the buffers fetched to from copies in the card's memory (the
/// relay's [`RelayFetch::buffer`], [`CardWork::fetched`]) shrink, or go,
/// under memory pressure once their size was not needed for two seconds
/// ([`shrink_fetch`]). They only grew before: one burst kept its peak for
/// the rest of the run. Off by default; `VICTORY_FETCH_SHRINK=1`: on.
/// Upstream's 1e050de6 (restored in 1b4b6cd4; on there by default, under
/// `VICTORY_IDLE_RECLAIM` with the idle-list reclaim, here apart). Not
/// measured on this base. What it gave back: [`FETCH_SHRUNK`].
fn fetch_shrink() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FETCH_SHRINK").is_some_and(|v| v == "1"))
}

/// With [`fetch_shrink`]: fetch buffers shrunk or let go since the start,
/// and the bytes that took off them. Only grows.
pub(crate) static FETCH_SHRUNK: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How long a fetch buffer's size must go unneeded before it may shrink.
const FETCH_REST_MS: u64 = 2_000;

/// [`shrink_fetch`]'s rule (upstream's `resize_fetch`, its shrinking half):
/// before a fetch of `needed` bytes into a buffer of `capacity` bytes whose
/// size was last needed at `large_at`, at `now`. `None`: as it is (the base
/// grows it after, as before); `Some(0)`: let go; `Some(n)`: a buffer of `n`
/// bytes instead. Sizes go by 16 MiB, as the base makes them; `large_at`
/// moves on when the size is needed and when the rule acts.
fn fetch_shrink_rule(capacity: u64, needed: u64, large_at: &mut u64, now: u64, pressured: bool) -> Option<u64> {
    let wanted = needed.next_multiple_of(16 << 20);
    if wanted >= capacity {
        *large_at = now;
        return None;
    }
    if !pressured || now.saturating_sub(*large_at) < FETCH_REST_MS {
        return None;
    }
    *large_at = now;
    Some(wanted)
}

#[cfg(test)]
#[test]
fn fetch_buffers_shrink_only_under_pressure_after_a_rest() {
    const MB16: u64 = 16 << 20;
    let mut at = 0;
    // Needed in full (or more: the base grows it after): kept, the time noted.
    assert_eq!(fetch_shrink_rule(4 * MB16, 4 * MB16, &mut at, 100, true), None);
    assert_eq!(at, 100);
    assert_eq!(fetch_shrink_rule(4 * MB16, 9 * MB16, &mut at, 200, true), None);
    assert_eq!(at, 200);
    // Smaller, but within two seconds, or without pressure: kept.
    assert_eq!(fetch_shrink_rule(4 * MB16, MB16, &mut at, 2_100, true), None);
    assert_eq!(fetch_shrink_rule(4 * MB16, MB16, &mut at, 9_000, false), None);
    assert_eq!(at, 200);
    // Under pressure after the rest: to the 16 MiB step of the need, the time noted.
    assert_eq!(fetch_shrink_rule(4 * MB16, MB16 + 1, &mut at, 2_200, true), Some(2 * MB16));
    assert_eq!(at, 2_200);
    // Nothing needed: let go.
    assert_eq!(fetch_shrink_rule(2 * MB16, 0, &mut at, 4_200, true), Some(0));
    // No buffer and nothing needed: nothing.
    assert_eq!(fetch_shrink_rule(0, 0, &mut at, 9_000, true), None);
    // A clock read earlier than the note does not count as a rest.
    let mut at = 5_000;
    assert_eq!(fetch_shrink_rule(4 * MB16, 0, &mut at, 1_000, true), None);
}

/// With [`fetch_shrink`], before a fetch of `needed` bytes (none: nothing to
/// fetch this time): shrinks or lets go of `buffer` by [`fetch_shrink_rule`].
/// Called where the base grows the buffer, before it, by the one thread that
/// uses it (the relay thread for [`RelayFetch`]; under the submission lock
/// for [`CardWork`]); the last fetch into it was waited for on its fence
/// and the merges out of it were done before that thread came back here,
/// as the base's growth, which drops the old buffer at the same place,
/// relies on. A refused smaller buffer leaves the old one.
fn shrink_fetch(host: &Host, buffer: &mut Option<(ID3D12Resource, usize, u64)>, large_at: &mut u64, needed: u64) {
    let capacity = buffer.as_ref().map_or(0, |b| b.2);
    let Some(wanted) = fetch_shrink_rule(capacity, needed, large_at, now_ms(), crate::residency::pressured()) else {
        return;
    };
    let smaller = if wanted == 0 {
        None
    } else {
        match host.shared_buffer(wanted) {
            Some((b, data)) => Some((b, data as usize, wanted)),
            None => return,
        }
    };
    *buffer = smaller;
    FETCH_SHRUNK[0].fetch_add(1, Ordering::Relaxed);
    FETCH_SHRUNK[1].fetch_add(capacity - wanted, Ordering::Relaxed);
}

/// For the periodic memory lines (`crate::copystat`): what the switches
/// that give memory back early gave back since the start, a line for each
/// switch that is on (none with all of them off).
pub(crate) fn log_given_back_early() {
    if scratch_at_landing() {
        let s: Vec<u64> = SCRATCH_AT_LANDING.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "memory given back early (VICTORY_SCRATCH_AT_LANDING=1) since the start: {} scratch chunks {:.1} MB went \
             to the spare pool when their list's submission landed; {} chunks {:.1} MB found no room there and \
             waited for their list's reset, as before",
            s[0],
            s[1] as f64 / (1u64 << 20) as f64,
            s[2],
            s[3] as f64 / (1u64 << 20) as f64,
        );
    }
    if crate::list::idle_reclaim() {
        use crate::list::IDLE_RECLAIMED as R;
        let (lists, kept) = (R[0].load(Ordering::Relaxed), R[1].load(Ordering::Relaxed));
        tracing::info!(
            "memory given back early (VICTORY_IDLE_RECLAIM=1) since the start: {lists} idle host lists destroyed \
             under memory pressure (about {:.0} MB at the 0.68 MB a list cost in run 69, an estimate), with {:.1} MB \
             of scratch they kept",
            lists as f64 * 0.68,
            kept as f64 / (1u64 << 20) as f64,
        );
    }
    if fetch_shrink() {
        let (n, bytes) = (FETCH_SHRUNK[0].load(Ordering::Relaxed), FETCH_SHRUNK[1].load(Ordering::Relaxed));
        tracing::info!(
            "memory given back early (VICTORY_FETCH_SHRINK=1) since the start: {n} fetch buffers shrunk or let go \
             under memory pressure, {:.0} MB off them",
            bytes as f64 / (1u64 << 20) as f64,
        );
    }
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
    /// The fewest bytes kept since the last [`Spare::trim`]: kept all that
    /// while and never asked for (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0).
    low: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0, low: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        self.low = self.low.min(self.bytes);
        Some(self.kept.remove(at).0)
    }

    /// With [`allocator_trim`]: takes out the oldest things kept, up to the
    /// fewest bytes kept since the last trim (none of those was asked for in
    /// all that time), to be freed. The first trim knows no window yet and
    /// takes nothing.
    #[cfg(test)]
    fn trim(&mut self) -> Vec<(T, u64)> {
        self.trim_limited(0, usize::MAX)
    }

    /// As [`Spare::trim`], preserving a warm `floor` of bytes and taking at
    /// most `max_items` per call so synchronous recycle paths never dump a
    /// large batch of buffers in one stall.
    fn trim_limited(&mut self, floor: u64, max_items: usize) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        let mut left = self.low.saturating_sub(floor);
        while out.len() < max_items
            && let Some(at) = self.kept.iter().position(|(_, s)| *s <= left)
        {
            let (thing, size) = self.kept.remove(at);
            left -= size;
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.bytes;
        out
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// Whether [`HostList`] scratch chunks use CPU write-back (`L0`) memory
/// instead of write-combined upload memory (on by default;
/// `VICTORY_SCRATCH_WB=0`: write-combined upload heap, as before).
/// Scratch chunks hold a small hot working set (~4–12 MiB of constant buffers,
/// draw arguments and uniforms) that fits in L3/3D V-Cache, cutting batch fill
/// and command translation latency while staying coherent for GPU reads.
fn scratch_wb() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_WB").is_none_or(|v| v != "0"))
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    let count = crate::cpu_counts::enabled();
    if count {
        crate::cpu_counts::REQUESTS.add(1);
    }
    if scratch_pool()
        && let Some(chunk) = {
            let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let taken = spare.take(size);
            if count && taken.is_none() {
                crate::cpu_counts::MISSES.add(1);
                if size == SCRATCH_FIRST && spare.kept.iter().any(|(_, bytes)| *bytes == SCRATCH_CHUNK) {
                    crate::cpu_counts::LARGER.add(1);
                }
            }
            taken
        }
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let start = count.then(std::time::Instant::now);
    let (buffer, data) = if scratch_wb() {
        host.writeback_upload_buffer(size).or_else(|| host.upload_buffer(size))?
    } else {
        host.upload_buffer(size)?
    };
    if let Some(start) = start {
        crate::cpu_counts::CREATE_NS.elapsed(start);
        crate::cpu_counts::CREATED.add(1);
    }
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // With `VICTORY_ALLOCATOR_TRIM=1`, every ten seconds: the chunks kept all
    // that while and never taken go too (memory stack by skornuta,
    // skornuta/victory-memory-stack 57fb136, GPL-3.0). Preserve the hot scratch
    // working-set floor when `VICTORY_RESIDENT_FAST=1` and cap synchronous
    // drops per call so `late_helper` never hitches on a big batch.
    if allocator_trim().is_some() {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last + 10_000 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            let floor = if resident_fast() && !crate::residency::critical_commit() {
                SCRATCH_FAST_FLOOR
            } else {
                0
            };
            // Always keep synchronous `late_helper` drops bounded even under
            // `critical_commit()` (bulk reclaim stays paced on `victory-sweep`).
            let max_items = 4;
            let trimmed = SPARE.lock().unwrap_or_else(|e| e.into_inner()).trim_limited(floor, max_items);
            for (chunk, size) in trimmed {
                ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                SPARE_TRIMMED.fetch_add(size, Ordering::Relaxed);
                freed.push(chunk);
            }
        }
    }
    // Freed outside the lock.
    free_scratch(freed);
}

fn free_scratch<T>(freed: Vec<T>) {
    if crate::cpu_counts::enabled() && !freed.is_empty() {
        let count = freed.len() as u64;
        let start = std::time::Instant::now();
        drop(freed);
        crate::cpu_counts::FREE_NS.elapsed(start);
        crate::cpu_counts::FREED.add(count);
    }
}

fn free_scratch_paced<T>(step: &'static str, freed: Vec<T>, batch: usize) {
    if freed.is_empty() {
        return;
    }
    if crate::cpu_counts::enabled() {
        let count = freed.len() as u64;
        let start = std::time::Instant::now();
        sweeper::drop_paced(step, freed, batch);
        crate::cpu_counts::FREE_NS.elapsed(start);
        crate::cpu_counts::FREED.add(count);
    } else {
        sweeper::drop_paced(step, freed, batch);
    }
}

/// [`give_chunks`] for a list whose submission has landed but which is reset
/// only after the bury lag ([`HostList::release_scratch`]): the chunks the
/// spare pool takes go there, and the others are handed back, to be freed
/// at that reset as before (nothing is freed earlier than it was, so no
/// allocator trim here either).
fn spare_what_fits(chunks: Vec<(Chunk, u64)>) -> Vec<(Chunk, u64)> {
    let mut kept = Vec::new();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let limit = if keep_freed() && !crate::residency::limited_host_ram() {
        SPARE_KEPT
    } else {
        SPARE_MOST
    };
    for (chunk, size) in chunks {
        match spare.give(chunk, size, limit) {
            None => {
                ALIVE[3].fetch_add(1, Ordering::Relaxed);
                ALIVE[4].fetch_add(size, Ordering::Relaxed);
                SCRATCH_AT_LANDING[0].fetch_add(1, Ordering::Relaxed);
                SCRATCH_AT_LANDING[1].fetch_add(size, Ordering::Relaxed);
            }
            Some(chunk) => {
                SCRATCH_AT_LANDING[2].fetch_add(1, Ordering::Relaxed);
                SCRATCH_AT_LANDING[3].fetch_add(size, Ordering::Relaxed);
                kept.push((chunk, size));
            }
        }
    }
    kept
}

/// Bytes of spare scratch chunks freed by the trim ([`allocator_trim`])
/// since the start.
pub(crate) static SPARE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copy sources of [`HostList::upload`] no list holds: upload buffers,
/// then shared buffers, by size class.
static UPLOAD_SPARE: [Mutex<Spare<Chunk>>; 2] = [const { Mutex::new(Spare::new()) }; 2];

/// The most bytes [`UPLOAD_SPARE`] keeps of each kind
/// (`VICTORY_UPLOAD_POOL_MB`, 1024; 0: no pool, a buffer per copy as
/// before). Every copy a list recorded made a buffer of its own and waited
/// for it to be resident: 19,324 shared buffers and 9.3 s of waits in a
/// 5-minute session (RTX 4090).
fn upload_pool_most() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_POOL_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024)
    }) << 20
}

/// For the memory line of the spare pools (`crate::copystat`): the bytes
/// [`UPLOAD_SPARE`] keeps of upload and of shared buffers, and the bytes and
/// number of the submissions' send spares; `None` where a lock is busy
/// (each is only tried, one at a time, with no other lock held).
pub(crate) fn spare_bytes() -> ([Option<u64>; 2], Option<(u64, usize)>) {
    let uploads = std::array::from_fn(|i| UPLOAD_SPARE[i].try_lock().ok().map(|s| s.bytes));
    (uploads, send::spare_bytes())
}

fn take_upload(shared: bool, class: u64) -> Option<Chunk> {
    UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).take(class)
}

/// The copy sources of a list whose submissions have run.
fn give_uploads(pooled: Vec<(Chunk, u64, bool)>) {
    if pooled.is_empty() {
        return;
    }
    let most = upload_pool_most();
    let mut freed = Vec::new();
    for (chunk, class, shared) in pooled {
        if let Some(chunk) = UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).give(chunk, class, most) {
            freed.push(chunk);
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Hot working-set floors preserved under normal host memory pressure when
/// `VICTORY_RESIDENT_FAST=1` (dropped to 0 on `critical_commit()` or OOM
/// retry), stopping the once-a-second destroy/recreate `MakeResident` churn
/// on `victory-list-*` and `victory-submit`. 64 MiB covers the active 12-worker
/// scratch working set (32 MiB churned ~25-50 chunks/sec -> 48-136 ms trims).
const SCRATCH_FAST_FLOOR: u64 = 64 << 20;
const UPLOAD_FAST_FLOOR: u64 = 16 << 20;

fn spare_trim_limit(keeps_pressure: bool, fast: bool, critical_commit: bool, fast_floor: u64) -> u64 {
    if keeps_pressure {
        SPARE_MOST
    } else if fast && !critical_commit {
        fast_floor
    } else {
        0
    }
}

/// Under memory pressure: the kept copy sources down to [`SPARE_MOST`] of
/// each kind, the ones given last kept, while plenty of the PC's memory is
/// free ([`keeps_under_pressure`]); else [`UPLOAD_FAST_FLOOR`] when
/// `VICTORY_RESIDENT_FAST=1` and commit is not critical; else all of them.
fn trim_spare_uploads() {
    const MAX_PER_SWEEP: usize = 4;
    let critical = crate::residency::critical_commit();
    let most = spare_trim_limit(
        keeps_under_pressure(),
        resident_fast(),
        critical,
        UPLOAD_FAST_FLOOR,
    );
    // Always keep per-sweep drops bounded even under `critical_commit()` so
    // `the pressure trims` never triggers a WDDM teardown storm.
    let max_drop = if critical { MAX_PER_SWEEP * 2 } else { MAX_PER_SWEEP };
    let mut freed = Vec::new();
    let mut bytes = 0;
    for spare in &UPLOAD_SPARE {
        if freed.len() >= max_drop {
            break;
        }
        let mut spare = spare.lock().unwrap_or_else(|e| e.into_inner());
        while spare.bytes > most && !spare.kept.is_empty() && freed.len() < max_drop {
            let (chunk, size) = spare.kept.remove(0);
            spare.bytes -= size;
            bytes += size;
            freed.push(chunk);
        }
        spare.low = spare.low.min(spare.bytes);
    }
    count_spare(&SPARE_COUNT[0..2], freed.len() as u64, bytes);
    sweeper::drop_paced("the pressure trims", freed, 2);
}

/// Counts since the start, logged with the 5-second lines (logging only):
/// copy-source spares (0, 1) and scratch chunks (2, 3) let go by the
/// once-a-second trims, count and bytes; copy sources not found spare when
/// a list asked ([`HostList::upload`]), of 4 MiB or less (4, 5: a piece cut
/// from a kept block) and larger (6, 7: a buffer of its own), count and bytes.
static SPARE_COUNT: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Adds `n` and `bytes` to a pair of [`SPARE_COUNT`].
fn count_spare(pair: &[std::sync::atomic::AtomicU64], n: u64, bytes: u64) {
    if n > 0 {
        pair[0].fetch_add(n, Ordering::Relaxed);
        pair[1].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// A copy source of `class` bytes not found spare: counted small or large.
fn count_upload_miss(counts: &[std::sync::atomic::AtomicU64; 8], class: u64) {
    let at = if class <= 4 << 20 { 4 } else { 6 };
    count_spare(&counts[at..at + 2], 1, class);
}

/// The line of [`SPARE_COUNT`].
fn spare_count_text(counts: &[std::sync::atomic::AtomicU64; 8]) -> String {
    let [a, b, c, d, e, f, g, h] = counts.each_ref().map(|n| n.load(Ordering::Relaxed));
    let mb = |n: u64| n as f64 / f64::from(1 << 20);
    format!(
        "spares since the start: let go by the trims {a} copy sources {:.0} MB, {c} scratch chunks {:.0} MB; copy sources not found spare {e} of 4 MiB or less {:.0} MB, {g} larger {:.0} MB",
        mb(b),
        mb(d),
        mb(f),
        mb(h)
    )
}

#[cfg(test)]
#[test]
fn spare_counts_add_up_and_split_at_4_mib() {
    let counts: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
    count_spare(&counts[0..2], 3, 3 << 20);
    count_spare(&counts[0..2], 0, 0);
    count_spare(&counts[2..4], 2, 8 << 20);
    count_upload_miss(&counts, 64 << 10);
    count_upload_miss(&counts, 4 << 20);
    count_upload_miss(&counts, 8 << 20);
    let got = counts.each_ref().map(|n| n.load(Ordering::Relaxed));
    assert_eq!(got, [3, 3 << 20, 2, 8 << 20, 2, (4 << 20) + (64 << 10), 1, 8 << 20]);
    assert_eq!(
        spare_count_text(&counts),
        "spares since the start: let go by the trims 3 copy sources 3 MB, 2 scratch chunks 8 MB; copy sources not found \
         spare 2 of 4 MiB or less 4 MB, 1 larger 8 MB"
    );
}

/// Whether spares are kept, down to [`SPARE_MOST`], under memory pressure:
/// with 8 GiB or more of the PC's memory free. The pressure is then the
/// commit limit's, not the memory's: with 64 GB and a system-managed page
/// file the commit headroom stays under 4 GiB while the title runs, with
/// 20 GB of memory free, and the spares freed every second were made again
/// at once (RTX 4090: 12,925 chunks, 13.5 GB and 7.7 s of waits in a
/// 5-minute session). With memory short they all go, as before: on a
/// 16 GB PC keeping them cost some 40 ms a frame of waits for flights
/// (PR #57).
fn keeps_under_pressure() -> bool {
    crate::residency::physical_free() >= 8 << 30
}

/// Opt-in `VICTORY_SPARE_FLOOR=<MB|1>` (unset: off): keeps a hot scratch-chunk
/// floor (default 16 MiB for `=1`/`on`/`true`, or `1..=64` MiB) under host
/// memory pressure as long as at least 1 GiB of physical RAM remains free,
/// preventing `trim_spare_chunks()`'s 1.5 s sweep from draining `SPARE` to 0
/// on RT-OFF and triggering synchronous `MakeResident` stalls on `victory-list-*`.
fn parse_spare_floor(raw: Option<&str>) -> Option<u64> {
    let s = raw?.trim();
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return None;
    }
    if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") {
        return Some(16 << 20);
    }
    let mb: u64 = s.parse().ok()?;
    (mb > 0).then(|| mb.clamp(1, 64) << 20)
}

fn spare_floor_override() -> Option<u64> {
    static FLOOR: OnceLock<Option<u64>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let floor = parse_spare_floor(std::env::var("VICTORY_SPARE_FLOOR").ok().as_deref());
        if let Some(bytes) = floor {
            tracing::info!(mb = bytes >> 20, "hot scratch-chunk pressure floor enabled (VICTORY_SPARE_FLOOR)");
        }
        floor
    })
}

/// Hot scratch-chunk floor kept under host memory pressure (`trim_spare_chunks`).
/// Non-RT stays 0 when `physical_free < 8 GiB` (100% unchanged unless
/// `VICTORY_SPARE_FLOOR` or `VICTORY_HW_RT_SPARE_FLOOR=1` is set). Under
/// `VICTORY_HW_RT=1` (unless `=0`), keeps a small 16 MiB floor while at least
/// 2 GiB of physical RAM remain free so the 1.5 s pressure sweep does not drain
/// `SPARE` to 0 and trigger a synchronous `MakeResident` reallocation storm on
/// `victory-list-*`.
#[cfg_attr(not(test), allow(dead_code))]
fn spare_pressure_floor_for(physical_free: u64, hw_rt: bool, raw_switch: Option<&str>) -> u64 {
    spare_pressure_floor_with_override(physical_free, hw_rt, raw_switch, None)
}

fn spare_pressure_floor_with_override(
    physical_free: u64,
    hw_rt: bool,
    raw_switch: Option<&str>,
    override_bytes: Option<u64>,
) -> u64 {
    if physical_free >= 8 << 30 {
        return SPARE_MOST;
    }
    if let Some(bytes) = override_bytes {
        return if physical_free >= 1 << 30 { bytes } else { 0 };
    }
    let floor_on = crate::flicker_diag::parse_rt_default_flag(raw_switch, hw_rt);
    if floor_on && physical_free >= 2 << 30 {
        16 << 20
    } else {
        0
    }
}

/// Drops spare scratch chunks kept idle when host memory is pressured (down
/// to [`SPARE_MOST`] with [`keeps_under_pressure`], [`SCRATCH_FAST_FLOOR`]
/// under `VICTORY_RESIDENT_FAST=1` unless commit is critical, or the configured
/// hot floor under `VICTORY_SPARE_FLOOR` / `VICTORY_HW_RT=1`).
fn trim_spare_chunks() {
    const MAX_PER_SWEEP: usize = 8;
    let critical = crate::residency::critical_commit();
    let limit = if resident_fast() {
        spare_trim_limit(
            keeps_under_pressure(),
            true,
            critical,
            SCRATCH_FAST_FLOOR,
        )
    } else if critical && !keeps_under_pressure() {
        0
    } else {
        spare_pressure_floor_with_override(
            crate::residency::physical_free(),
            crate::hwrt::requested(),
            std::env::var("VICTORY_HW_RT_SPARE_FLOOR").ok().as_deref(),
            spare_floor_override(),
        )
    };
    // Always keep per-sweep drops bounded even under `critical_commit()` so
    // `the pressure trims` never triggers a WDDM teardown storm.
    let max_drop = if critical { MAX_PER_SWEEP * 2 } else { MAX_PER_SWEEP };
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            return;
        }
        // The chunks given last are kept; pace drops every pass.
        let mut freed = Vec::new();
        while spare.bytes > limit && !spare.kept.is_empty() && freed.len() < max_drop {
            let (chunk, size) = spare.kept.remove(0);
            spare.bytes -= size;
            freed.push((chunk, size));
        }
        spare.low = spare.low.min(spare.bytes);
        freed
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    count_spare(&SPARE_COUNT[2..4], count, bytes);
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    free_scratch_paced("the pressure trims", freed, 2);
}

/// Drops all spare scratch chunks kept idle to reclaim Windows committed
/// memory (e.g. before retrying a failed `VirtualAlloc(MEM_COMMIT)` under
/// `VICTORY_XMEM_SAFE=1`, ported from `b03c8817d`). Returns the bytes freed;
/// zero if the pool was already empty.
pub fn trim_spare_chunks_all() -> u64 {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            return 0;
        }
        spare.bytes = 0;
        spare.low = 0;
        std::mem::take(&mut spare.kept)
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    count_spare(&SPARE_COUNT[2..4], count, bytes);
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    free_scratch(freed);
    bytes
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// With [`fetch_shrink`]: when `fetched`'s size was last needed.
    fetched_large_at: u64,
    /// FIFO ring allocator over `differs` dwords for plans currently in flight.
    ring: CompareRing,
    /// The MARKS buffer the compare binds: write marks' own, made with the
    /// compare (`crate::write_marks::marks_gpu_of`; one buffer in all).
    marks_gpu: u64,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

const DEFAULT_COMPARE_PLANE_BYTES: u64 = 1 << 20;

/// The setting is the half-full trigger in KiB. Two equal planes share
/// the mapped resource, bounded to 32 MiB total.
fn compare_plane_bytes(kib: Option<&str>) -> u64 {
    kib.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(512).clamp(512, 8192) * 2048
}

fn allocate_compare_buffer<T>(
    requested: u64,
    mut allocate: impl FnMut(u64) -> Option<T>,
) -> Option<(u64, T)> {
    if let Some(buffer) = allocate(2 * requested) {
        return Some((requested, buffer));
    }
    if requested > DEFAULT_COMPARE_PLANE_BYTES {
        tracing::warn!(
            requested_trigger_kib = requested / 2048,
            requested_bytes = 2 * requested,
            fallback_trigger_kib = DEFAULT_COMPARE_PLANE_BYTES / 2048,
            fallback_bytes = 2 * DEFAULT_COMPARE_PLANE_BYTES,
            "larger compare result buffer could not be allocated; falling back to default size"
        );
        if let Some(buffer) = allocate(2 * DEFAULT_COMPARE_PLANE_BYTES) {
            return Some((DEFAULT_COMPARE_PLANE_BYTES, buffer));
        }
    }
    None
}

/// FIFO ring allocator over the `differs` dword plane in [`CardWork`].
///
/// Plans retire in strict fence order inside `card_done` / `card_done_deferred`
/// (with ID-matched fallback if ever retired out of order). Wrapping cleanly to
/// offset `0` once suffix room falls below 1/4 of capacity eliminates the
/// monotonic bump-pointer drains that stalled `victory-send` every ~1.3–2 s
/// when live in-flight differs usage is `< 80 KiB` of `2 MiB`.
pub(super) struct CompareRing {
    /// Total dwords in the `differs` plane (`work.differs.2 / 4`).
    cap: u32,
    /// Next write cursor (`0..=cap`), never strictly inside a live span.
    head: u32,
    /// Monotonic plan identifier for O(1) FIFO + safe out-of-order retirement.
    next_id: u64,
    /// Total dwords occupied by live in-flight plans.
    live_dwords: u32,
    /// In-flight plan spans `(id, start, end)` in allocation order.
    live: std::collections::VecDeque<(u64, u32, u32)>,
}

impl CompareRing {
    pub(super) fn new(cap: u32) -> Self {
        Self {
            cap,
            head: 0,
            next_id: 1,
            live_dwords: 0,
            live: std::collections::VecDeque::new(),
        }
    }

    #[inline]
    pub(super) fn live_dwords(&self) -> u32 {
        self.live_dwords
    }

    /// Returns a contiguous `[start, limit)` dword window disjoint from every
    /// currently live span, continuing at `self.head` while suffix room is
    /// `>= cap / 4` and wrapping to `0` once suffix room falls below `cap / 4`
    /// and the free prefix `[0, min_start)` is larger.
    pub(super) fn next_window(&self) -> (u32, u32) {
        if self.cap == 0 {
            return (0, 0);
        }
        let mut next_after_head = self.cap;
        let mut min_start = self.cap;
        let mut any_non_empty = false;
        for &(_, s, e) in &self.live {
            if s == e {
                continue;
            }
            any_non_empty = true;
            if s < min_start {
                min_start = s;
            }
            if s >= self.head && s < next_after_head {
                next_after_head = s;
            }
        }
        if !any_non_empty {
            return (0, self.cap);
        }
        let suffix_len = next_after_head.saturating_sub(self.head);
        let prefix_len = min_start;
        let wrap_threshold = (self.cap / 4).max(1);
        if suffix_len < wrap_threshold && prefix_len > suffix_len {
            (0, prefix_len)
        } else {
            (self.head, next_after_head)
        }
    }

    /// Whether the ring needs a GPU+relay drain before planning the next
    /// submission: only when contiguous free room drops below `cap / 4` OR
    /// live in-flight usage genuinely exceeds half of capacity.
    pub(super) fn is_low(&self) -> bool {
        if self.cap == 0 || self.live_dwords == 0 {
            return false;
        }
        let (start, limit) = self.next_window();
        let avail = limit.saturating_sub(start);
        avail < self.cap / 4 || u64::from(self.live_dwords) * 2 > u64::from(self.cap)
    }

    /// Records an allocated plan span `[start, end)` (`start <= end <= cap`)
    /// and returns its unique ring ID to pass to [`Self::retire`].
    pub(super) fn commit(&mut self, start: u32, end: u32) -> u64 {
        debug_assert!(start <= end && end <= self.cap);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let len = end.saturating_sub(start);
        if len > 0 {
            self.head = end;
            self.live_dwords = self.live_dwords.saturating_add(len);
        }
        self.live.push_back((id, start, end));
        id
    }

    /// Retires plan `id` once its compare results have been read. Resets the
    /// cursor to `0` when `!relay` or when the last live plan retires.
    pub(super) fn retire(&mut self, id: u64, relay: bool) {
        if let Some(&(front_id, s, e)) = self.live.front()
            && front_id == id
        {
            self.live.pop_front();
            self.live_dwords = self.live_dwords.saturating_sub(e.saturating_sub(s));
        } else if let Some(pos) = self.live.iter().position(|&(entry_id, _, _)| entry_id == id)
            && let Some((_, s, e)) = self.live.remove(pos)
        {
            self.live_dwords = self.live_dwords.saturating_sub(e.saturating_sub(s));
        }
        if !relay || self.live.is_empty() {
            self.live.clear();
            self.live_dwords = 0;
            self.head = 0;
        }
    }
}

#[cfg(test)]
fn compare_low(bytes: u64, capacity: u64) -> bool {
    bytes * 2 > capacity
}

#[cfg(test)]
fn retire_compare_plan(out: &mut u32, taken: &mut u32, relay: bool) {
    *out = out.saturating_sub(1);
    if !relay || *out == 0 {
        *taken = 0;
    }
}

#[cfg(test)]
mod compare_ring_tests {
    use super::CompareRing;

    #[test]
    fn steady_state_pipelining_wraps_without_ever_draining() {
        // 2 MiB differs plane = 524,288 dwords; simulate ~6,500 dwords/frame
        // across 3 pipelined frames (~19,500 live dwords < 80 KiB) for 500 frames
        // (>6 full laps around the ring). Live usage never hits drain fallback!
        let cap = 524_288u32;
        let mut ring = CompareRing::new(cap);
        let mut inflight: std::collections::VecDeque<(u64, u32, u32)> = std::collections::VecDeque::new();
        for step in 0..500u32 {
            assert!(!ring.is_low(), "unexpected drain at step {step}");
            let (start, limit) = ring.next_window();
            let need = 6_500 + (step % 500);
            assert!(limit - start >= need, "step {step}: window [{start}, {limit}) < {need}");
            let end = start + need;
            // Verify strict disjointness against every live span.
            for &(_, ls, le) in &inflight {
                assert!(end <= ls || start >= le, "overlap [{start}, {end}) vs [{ls}, {le})");
            }
            let id = ring.commit(start, end);
            inflight.push_back((id, start, end));
            if inflight.len() > 3 {
                let (old_id, _, _) = inflight.pop_front().unwrap();
                ring.retire(old_id, true);
            }
        }
        while let Some((old_id, _, _)) = inflight.pop_front() {
            ring.retire(old_id, true);
        }
        assert_eq!(ring.live_dwords(), 0);
        assert_eq!(ring.next_window(), (0, cap));
    }

    #[test]
    fn wraparound_exact_boundary_and_empty_plans() {
        let mut ring = CompareRing::new(100);
        let id1 = ring.commit(0, 70);
        let id2 = ring.commit(70, 80);
        // Suffix is [80, 100) = 20 < 25, prefix is [0, 0) = 0 -> stays at [80, 100).
        assert_eq!(ring.next_window(), (80, 100));
        // Retire id1 -> prefix [0, 70) = 70 > suffix 20 -> wraps cleanly to (0, 70)!
        ring.retire(id1, true);
        assert_eq!(ring.next_window(), (0, 70));
        assert!(!ring.is_low());
        // Empty plan (0 dwords) preserves head and live_dwords cleanly.
        let id_empty = ring.commit(0, 0);
        assert_eq!(ring.next_window(), (0, 70));
        // Allocate wrapped span [0, 15).
        let id3 = ring.commit(0, 15);
        assert_eq!(ring.next_window(), (15, 70));
        // Retire id2 -> wrapped span [0, 15) is now oldest, suffix opens up to 100!
        ring.retire(id2, true);
        assert_eq!(ring.next_window(), (15, 100));
        ring.retire(id_empty, true);
        ring.retire(id3, true);
        assert_eq!(ring.live_dwords(), 0);
        assert_eq!(ring.next_window(), (0, 100));
    }

    #[test]
    fn full_ring_and_drain_fallback() {
        let mut ring = CompareRing::new(100);
        let mut ids = Vec::new();
        // Fill past 50% without retiring -> must trigger drain fallback.
        let id1 = ring.commit(0, 30);
        ids.push(id1);
        assert!(!ring.is_low());
        let id2 = ring.commit(30, 55);
        ids.push(id2);
        assert!(ring.is_low(), "live_dwords=55 > 50% of 100 must trigger drain");
        // Even if forced to continue without draining, next_window stays disjoint.
        let (s, l) = ring.next_window();
        assert_eq!((s, l), (55, 100));
        let id3 = ring.commit(55, 100);
        ids.push(id3);
        assert_eq!(ring.next_window(), (100, 100));
        assert!(ring.is_low());
        // Drain all back-to-back -> ring resets cleanly to (0, 100).
        for id in ids {
            ring.retire(id, true);
        }
        assert!(!ring.is_low());
        assert_eq!(ring.next_window(), (0, 100));
    }

    #[test]
    fn non_relay_retire_resets_immediately_and_out_of_order_stays_disjoint() {
        let mut ring = CompareRing::new(100);
        let id1 = ring.commit(0, 20);
        let id2 = ring.commit(20, 40);
        let id3 = ring.commit(40, 60);
        // Out-of-order retirement of middle plan preserves disjointness.
        ring.retire(id2, true);
        assert_eq!(ring.live_dwords(), 40);
        assert_eq!(ring.next_window(), (60, 100));
        // Non-relay retirement clears whole ring.
        ring.retire(id1, false);
        assert_eq!(ring.live_dwords(), 0);
        assert_eq!(ring.next_window(), (0, 100));
        // Retiring stale id3 after clear is a safe no-op.
        ring.retire(id3, true);
        assert_eq!(ring.live_dwords(), 0);
    }
}

static COMPARE_DRAINS: AtomicU64 = AtomicU64::new(0);
static COMPARE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static COMPARE_HIGH_BYTES: AtomicU64 = AtomicU64::new(0);

fn compare_waited(time: std::time::Duration) {
    COMPARE_WAIT_US.fetch_add(time.as_micros() as u64, Ordering::Relaxed);
    COMPARE_DRAINS.fetch_add(1, Ordering::Relaxed);
}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#ifndef CHECK_BASE
#define CHECK_BASE 1048576u
#endif
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
    uint mark_base; // write marks: the copy's first dword in `marks` (0: none, `marks` untouched)
    // Write marks, bits: 1, honoured if honouring is on (every range over
    // the piece marked, the piece sure); 2, honouring is on: such a piece
    // whose mark is 0 is not read (its stored hash is its bytes'); 4, count
    // (CHECK): a state word per piece, 1 MiB above its result.
    uint kind;
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
// Write marks: a dword per piece of the copies, 1 where a shader stored
// since the piece's stored hash was last its bytes (see `card_pass`).
RWByteAddressBuffer marks : register(u2);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    // The piece's mark, clamped into the sink as the shaders' stores are
    // (327679: the last dword of `marks`); 1 (read) without marks.
    uint mark_at = min(mark_base + piece, 327679u) * 4u;
    // (A branch, not `?:`, which reads both sides: without a mark base
    // `marks` is not read at all.)
    uint mark = 1u;
    [branch] if (mark_base != 0u) mark = marks.Load(mark_at);
    // Honoured and not marked: not read (the whole group alike, so the
    // sync below is reached by all of it).
    bool skip = (kind & 3u) == 3u && compare != 0u && mark == 0u;
    // CHECK: what the piece was (bit 0: told; 1: its mark; 2: changed; 3: honoured if marks allow).
    bool count = (kind & 4u) != 0u && mark_base != 0u && compare != 0u;
    if (skip) hi = lo;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    if (skip) {
        // Unchanged since its hash was stored: the stored hash, folded, no
        // flag; the hash and the mark left.
        uint4 s = hashes.Load4(piece * 16u);
        differs.Store(out_at + id.x * 4u, (s.x ^ (s.y * 3u) ^ (s.z * 5u) ^ (s.w * 7u)) << 1u);
        if (count) differs.Store(CHECK_BASE + out_at + id.x * 4u, 9u);
        return;
    }
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        uint flag = any(h != hashes.Load4(piece * 16u)) ? 1u : 0u;
        differs.Store(out_at + id.x * 4u, (folded << 1u) | flag);
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
        // Write marks: 0 once the stored hash is the bytes' (stored now, or
        // the same); a changed piece that keeps its old hash (mode 1): 1,
        // so that it is read again.
        if (mark_base != 0u) marks.Store(mark_at, (compare == 1u && flag != 0u) ? 1u : 0u);
        if (count) differs.Store(CHECK_BASE + out_at + id.x * 4u, 1u | (min(mark, 1u) << 1u) | (flag << 2u) | ((kind & 1u) << 3u));
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

fn compare_source(capacity: u64) -> std::borrow::Cow<'static, str> {
    if capacity == 1 << 20 {
        return std::borrow::Cow::Borrowed(CARD_COMPARE);
    }
    std::borrow::Cow::Owned(format!("#define CHECK_BASE {capacity}u\n{CARD_COMPARE}"))
}

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// A list with [`CARD_COMPARE`]'s root signature and pipeline set, and the
/// MARKS buffer (write marks) bound: made only by [`bind_compare`], asked
/// for by every pass of the compare ([`card_pass`]), so that no list runs
/// the compare with a root parameter left unset (a card fault).
pub(crate) struct BoundCompare<'a> {
    list: &'a ID3D12GraphicsCommandList,
}

/// Sets [`CARD_COMPARE`]'s root signature `root` and pipeline `pso` on
/// `list`, and binds the MARKS buffer at `marks_gpu`
/// (`crate::write_marks::marks_gpu`; a live buffer of
/// `victory_shader::emit::MARK_BUFFER_DWORDS` dwords once the compare
/// declares it). The only way to [`card_pass`]. Every list that runs the
/// compare goes through it, tests too: no other `SetComputeRootSignature`
/// with the compare's root signature.
///
/// # Safety
/// The list is open; `root` and `pso` are the compare's.
pub(crate) unsafe fn bind_compare<'a>(
    list: &'a ID3D12GraphicsCommandList,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    marks_gpu: u64,
) -> BoundCompare<'a> {
    // SAFETY: the caller's; MARKS is the compare's root parameter 4 (u2),
    // `MARK_BUFFER_DWORDS` long (the compare's index is clamped to that). A
    // pass not told a copy's marks (`mark_base` 0) neither reads nor writes
    // it, but a root view is set in every list all the same.
    unsafe {
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        list.SetComputeRootUnorderedAccessView(4, marks_gpu);
    }
    BoundCompare { list }
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold. `kind`: `crate::write_marks::KIND_FULL` or
/// `KIND_HONOURED` (never with mode 0: its result would land at `at`, another
/// range's), with [`compare_plan::SKIP`] (honouring is on) and
/// [`compare_plan::COUNT`] (CHECK) beside it.
///
/// `mark_base`: the copy's first MARKS dword (`Shadow::mark_base`), 0 for
/// none. With one, the pass keeps the marks: a piece compared in mode 2, or
/// found the same, gets mark 0 (its stored hash is its bytes'); a piece
/// found changed in mode 1 (its hash kept) gets 1; mode 0 and a piece not
/// read leave it. So a piece whose mark is 0, and which is not unsure
/// (`crate::shadow::Unsure`), has its bytes' hash stored: what an honoured
/// pass relies on to skip it.
///
/// # Safety
/// The compare's buffers are set on the bound list, and the pieces lie in
/// the buffer.
unsafe fn card_pass(bound: &BoundCompare<'_>, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32, kind: u32, mark_base: u32) {
    debug_assert!(kind & crate::write_marks::KIND_HONOURED == 0 || mode != 0, "an honoured compare in mode 0");
    debug_assert!(kind == crate::write_marks::KIND_FULL || mark_base != 0, "an honoured or counted compare without marks");
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode, mark_base, kind];
        // SAFETY: the caller's.
        unsafe { card_dispatch(bound, &constants, n) };
        done += n;
    }
}

/// One dispatch of [`CARD_COMPARE`] with its eight constants (first piece,
/// skew, size, pieces, results' byte, mode, MARKS base, kind), `groups`
/// groups.
///
/// # Safety
/// As [`card_pass`]'s.
pub(crate) unsafe fn card_dispatch(bound: &BoundCompare<'_>, constants: &[u32; 8], groups: u32) {
    // SAFETY: the caller's.
    unsafe {
        bound.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        bound.list.Dispatch(groups, 1, 1);
    }
}

/// The MARKS buffer the compare binds: write marks' own (`MARK_BUFFER_DWORDS`
/// long, the compare clamps to that), made with the compare whether marks
/// are on or not; with them off no pass is told a copy's marks (`mark_base` 0).
fn compare_marks_gpu(work: &CardWork) -> u64 {
    work.marks_gpu
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Whether a declared range the compare has no room for (its results area
/// full) has its pieces' hashes stored anew behind the submission's lists, as
/// a compare of the relay does (`VICTORY_COMPARE_FULL_REHASH`; on, `0` turns
/// it off).
///
/// Why: such a range is fetched whole, without a compare, and the fetch lands
/// in title memory; but the card's hashes of its pieces stay those of before
/// the submission. A later shader that writes the old bytes back then
/// compares equal to them, nothing is fetched, and title memory keeps the
/// bytes of the uncompared fetch (review of eb78943d2, finding 1). Stored
/// anew at the place the compare's would be (after the lists, before the
/// fetch), the hashes are those of the bytes the fetch takes.
fn compare_full_rehash() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPARE_FULL_REHASH").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Ranges fetched without a compare whose hashes were stored anew
/// (`compare_full_rehash`), since the start.
static CARD_FULL_REHASHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }

    /// `VICTORY_GPU_RO_CHECK=1` (`crate::gpu_ro::check_on`), or
    /// `VICTORY_GPU_RO_PLAN=1` while active: every compared 64 KiB piece that
    /// changed on the card is looked at against title memory read-only for
    /// the card (`crate::gpu_ro::check`: a warning, or the planner's
    /// exclusion turned off).
    fn check_gpu_ro(&self, differs: &[u32]) {
        if !crate::gpu_ro::watching() {
            return;
        }
        for r in self.ranges.iter().filter(|r| !r.picked && r.compared) {
            let (base, shadow_len) = r.shadow.span();
            for p in 0..r.span.pieces {
                if !differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                crate::gpu_ro::check(base + lo as u64, (hi - lo) as u64, "card compare", (base, shadow_len), true);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    /// What is fetched where pieces differ: the declared ranges' byte
    /// spans, and those looked at (each reads its pieces' results from
    /// `at`, which `runs` fill).
    ranges: Vec<CardRange>,
    /// What the compare goes over: each piece once ([`compare_plan`]).
    runs: Vec<crate::write_marks::CompareRun>,
    /// Its compare wrote a state word per piece for CHECK
    /// ([`compare_plan::count_back`]).
    counted: bool,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Sends>,
    /// Held through completion of the DIRECT commands consuming the copy.
    upload_slot: Option<upq::Slot>,
    /// Ring slot ID inside [`CardWork::ring`], retired in [`Host::card_done`].
    ring_id: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy;
    /// whether write marks cover it ([`DeclRange::marked`]).
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
pub(super) const STEP_PLACED: u8 = 1 << 0;
pub(super) const STEP_GPU_WRITE: u8 = 1 << 1;
pub(super) const STEP_TEXTURE: u8 = 1 << 2;
pub(super) const STEP_COPY: u8 = 1 << 3;
pub(super) const STEP_FILL: u8 = 1 << 4;
pub(super) const STEP_RUN: u8 = 1 << 5;
pub(super) const STEP_HOST: u8 = 1 << 6;
pub(super) const STEP_PLANE: u8 = 1 << 7;

#[derive(Default)]
struct Deferred {
    /// Texture passes opened when the list closed (`crate::texture::hoist`):
    /// its submission waits for those. `None`: not closed through
    /// [`HostList::close`], all are waited for.
    upload_mark: Option<u64>,
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Bitmask of non-`Refresh` step kinds pushed via [`Deferred::push_step`].
    step_flags: u8,
    /// Number of entries in `copies` accounted for by `step_flags` (if a test
    /// mutates `copies` directly, `step_flags_len != copies.len()` falls back
    /// conservatively to scanning).
    step_flags_len: usize,
    uploads: Vec<ID3D12Resource>,
    /// Copy sources from [`HostList::upload`]'s pool: the buffer, its size
    /// class, whether it is a shared buffer. Given back to the pool when the
    /// list is reset.
    pooled: Vec<(Chunk, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// Transient upload buffers (`VICTORY_TEX_COPIES_RELEASE=1`) read by this
    /// list's prelude copies; released outside `self.deferred()` lock on reset
    /// (with standalone buffers offloaded to `retire`).
    transient_staging: Vec<std::sync::Arc<crate::texture::UploadBuf>>,
    /// Uploads other lists' texture passes recorded, claimed by this list's
    /// prelude ahead of its own (`crate::texture::hoist`): held as long.
    hoisted_uploads: Vec<crate::texture::PreludeUpload>,
    /// Title textures whose staging buffer the list's prelude detiles on the
    /// card before the list copies from it (`crate::gpudetile`).
    detiles: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Arbitrary owned guards held until the list finishes and resets
    /// ([`HostList::hold`], e.g. hardware RT scratch/readback leases).
    held: Vec<Box<dyn Send>>,
    /// Card-owned (`VICTORY_CARD_OWNER=1`) host buffer copies kept alive until
    /// list reset without pushing `Step::Refresh` (zero watch/refresh overhead,
    /// adapted from Larp's `HostList::hold_copy`, GPL-3.0-or-later).
    held_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize, bool), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<RecordedWrite>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// Ranges `[dst, dst + len)` written on the GPU by `Step::Placed` in
    /// this recording, in order, with the destination host copy.
    placed_written: Vec<(usize, usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// Current per-recording GPU buffer `(buffer, capacity, used, dirty)` for
    /// inline placed constant snapshots ([`place`]). `dirty` is true when the
    /// buffer came reused from `card_spare` so unaligned padding tails are
    /// zero-filled from `Host::zero_pad_256`.
    placed_cbv: Option<(ID3D12Resource, u64, u64, bool)>,
    /// Title ranges shaders were declared to write since a batched clamp
    /// pass opened ([`HostList::batch_opened`]).
    batch_writes: Option<crate::indirect::batch::WriteLog>,
    /// `VICTORY_CLAMP_AHEAD=1`: pre-write batched indirect clamps deferred to
    /// submission-time hoist lists.
    hoisted_clamps: Vec<crate::indirect::HoistedClamp>,
    /// `VICTORY_CLAMP_AHEAD=1`: whether `card_budget` zeroing was deferred to
    /// the submission-time hoist list.
    hoisted_budget_zero: bool,
    /// `VICTORY_CLAMP_AHEAD=1`: whether an inline clamp also ran in `list.list`
    /// after a buffer write (leaving `card_budget_out` to `HostList::close`).
    had_inline_clamp: bool,
    /// Velocity-pass camera samples recorded in this list for FSR 4 ML frame
    /// generation (Darner GPL-3.0-or-later; untouched unless FSR 4 ML is active).
    framegen_camera: crate::streamline::fsr::camera::Recording,
    /// Depth/motion snapshots kept alive until this list finishes executing on
    /// the GPU and resets (Darner PR #139 / `cb2aef4`, GPL-3.0-or-later).
    fg_snapshots: Vec<std::sync::Arc<crate::streamline::FgSnapshot>>,
}

/// [`HostList::alias_seen`]'s counts, kept until the list is reset.
#[derive(Default)]
struct AliasWrites {
    /// Moves into a write state, by host copy.
    written: std::collections::HashMap<usize, u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// The (host copy, count) each alias view was last copied at, by view.
    seen: std::collections::HashMap<usize, (usize, u64), std::hash::BuildHasherDefault<AddressHash>>,
}

impl AliasWrites {
    /// Clears entries while retaining bounded capacity across `HostList::reset`
    /// (`VICTORY_LIST_FAST_V2=1`).
    fn clear_keep_capacity(&mut self) {
        let Self { written, seen } = self;
        written.clear();
        if written.capacity() > 512 {
            written.shrink_to(128);
        }
        seen.clear();
        if seen.capacity() > 512 {
            seen.shrink_to(128);
        }
    }
}

impl Deferred {
    /// Clears all per-recording state identically to `*self = Deferred::default()`
    /// (including `ALIVE[6..7]` accounting and pool returns) while retaining
    /// bounded container capacity across `HostList::reset` (`VICTORY_LIST_FAST_V2=1`).
    /// Returns drained `transient_staging` buffers so the caller can retire
    /// standalone ones outside `self.deferred()` lock.
    fn clear_keep_capacity(&mut self) -> Vec<std::sync::Arc<crate::texture::UploadBuf>> {
        let Self {
            upload_mark,
            copies,
            step_flags,
            step_flags_len,
            uploads,
            pooled,
            plane_uploads,
            prelude_uploads,
            transient_staging,
            hoisted_uploads,
            detiles,
            upload_bytes,
            kept,
            held,
            held_shadows,
            bound,
            refreshed,
            gpu_written,
            filled,
            textures,
            writes,
            backs,
            back_wanted,
            texture_backs,
            budget_zeroed,
            indirect_readable,
            placed_written,
            placed_cbv,
            batch_writes,
            hoisted_clamps,
            hoisted_budget_zero,
            had_inline_clamp,
            framegen_camera,
            fg_snapshots,
        } = self;
        *upload_mark = None;
        if !plane_uploads.is_empty() {
            give_chunks(std::mem::take(plane_uploads));
        }
        if !pooled.is_empty() {
            give_uploads(std::mem::take(pooled));
        }
        if !uploads.is_empty() {
            ALIVE[6].fetch_sub(uploads.len() as u64, Ordering::Relaxed);
            uploads.clear();
        }
        if *upload_bytes != 0 {
            ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
            *upload_bytes = 0;
        }
        copies.clear();
        if copies.capacity() > 4096 {
            copies.shrink_to(1024);
        }
        *step_flags = 0;
        *step_flags_len = 0;
        if uploads.capacity() > 256 {
            uploads.shrink_to(64);
        }
        prelude_uploads.clear();
        if prelude_uploads.capacity() > 256 {
            prelude_uploads.shrink_to(64);
        }
        let drained_transient = std::mem::take(transient_staging);
        hoisted_uploads.clear();
        if hoisted_uploads.capacity() > 256 {
            hoisted_uploads.shrink_to(64);
        }
        detiles.clear();
        if detiles.capacity() > 256 {
            detiles.shrink_to(64);
        }
        kept.clear();
        if kept.capacity() > 1024 {
            kept.shrink_to(256);
        }
        held.clear();
        if held.capacity() > 256 {
            held.shrink_to(64);
        }
        held_shadows.clear();
        if held_shadows.capacity() > 256 {
            held_shadows.shrink_to(64);
        }
        bound.clear();
        if bound.capacity() > 512 {
            bound.shrink_to(128);
        }
        refreshed.clear();
        if refreshed.capacity() > 2048 {
            refreshed.shrink_to(512);
        }
        gpu_written.clear();
        if gpu_written.capacity() > 512 {
            gpu_written.shrink_to(128);
        }
        filled.clear();
        if filled.capacity() > 512 {
            filled.shrink_to(128);
        }
        textures.clear();
        if textures.capacity() > 512 {
            textures.shrink_to(128);
        }
        writes.clear();
        if writes.capacity() > 512 {
            writes.shrink_to(128);
        }
        if !backs.is_empty() {
            give_read_back_buffers(backs.drain(..).map(|(b, _, _)| b));
        }
        if backs.capacity() > 128 {
            backs.shrink_to(32);
        }
        back_wanted.clear();
        if back_wanted.capacity() > 128 {
            back_wanted.shrink_to(32);
        }
        if !texture_backs.is_empty() {
            give_read_back_buffers(texture_backs.drain(..).map(crate::texback::Back::into_buffer));
        }
        if texture_backs.capacity() > 128 {
            texture_backs.shrink_to(32);
        }
        *budget_zeroed = false;
        *indirect_readable = 0;
        placed_written.clear();
        if placed_written.capacity() > 512 {
            placed_written.shrink_to(128);
        }
        *placed_cbv = None;
        *batch_writes = None;
        hoisted_clamps.clear();
        if hoisted_clamps.capacity() > 128 {
            hoisted_clamps.shrink_to(32);
        }
        *hoisted_budget_zero = false;
        *had_inline_clamp = false;
        *framegen_camera = crate::streamline::fsr::camera::Recording::default();
        fg_snapshots.clear();
        if fg_snapshots.capacity() > 64 {
            fg_snapshots.shrink_to(16);
        }
        drained_transient
    }
    #[inline]
    fn step_flag(step: &Step) -> u8 {
        match step {
            Step::Placed(_) => STEP_PLACED,
            Step::GpuWrite(..) => STEP_GPU_WRITE,
            Step::Texture(_) => STEP_TEXTURE,
            Step::Copy(..) => STEP_COPY,
            Step::Fill(..) => STEP_FILL,
            Step::Run(_) => STEP_RUN,
            Step::Host(..) => STEP_HOST,
            Step::Plane(..) => STEP_PLANE,
            Step::Refresh(..) => 0,
        }
    }

    #[inline]
    pub(super) fn push_step(&mut self, step: Step) {
        self.step_flags |= Self::step_flag(&step);
        self.copies.push(step);
        self.step_flags_len = self.copies.len();
    }

    #[inline]
    pub(super) fn has_step_flag(&self, flag: u8) -> bool {
        self.step_flags_len != self.copies.len() || (self.step_flags & flag) != 0
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_uploads(std::mem::take(&mut self.pooled));
        if !self.backs.is_empty() {
            give_read_back_buffers(self.backs.drain(..).map(|(b, _, _)| b));
        }
        if !self.texture_backs.is_empty() {
            give_read_back_buffers(self.texture_backs.drain(..).map(crate::texback::Back::into_buffer));
        }
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// Zero-allocation equivalent of [`landable`] directly over `Line::line`
/// (`VICTORY_PRESENT_OVERLAP=1` relay-lock trim).
fn landable_late(items: &[Late], completed: u64) -> usize {
    items.iter().position(|l| matches!(l, Late::Run(f) if f.fence > completed)).unwrap_or(items.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod relay_tests;

mod compare_fetch_fast;
pub(crate) use compare_fetch_fast::compare_fetch_fast;

mod retire_batch;

/// Default in-flight list ceiling (`late_most`) when `VICTORY_FLIGHT_PACE=1`
/// and `VICTORY_LATE_WAIT_LISTS` is unset (~2.4 frames at 205-216 lists/frame,
/// replacing the 256-list / 1.19-frame default that stalled `victory-submit`
/// mid-frame in `WHY_MOST`).
const FLIGHT_PACE_LISTS: usize = 512;

/// Whether flight-pipeline pacing fixes are enabled (`VICTORY_FLIGHT_PACE=1`,
/// off by default; unset = exact `rel/v2.1-rc2` path):
/// 1. Raises default `late_most()` from 256 to 512 lists (unless explicitly
///    overridden via `VICTORY_LATE_WAIT_LISTS`) and drops `host.submitted`
///    before waiting in `WHY_MOST`.
/// 2. In `settle_now(WHY_FENCE | WHY_VALUE)` with `relay()` on, snapshots the
///    currently queued/settling item watermark under `host.submitted` + `LINE`,
///    releases `host.submitted` immediately, and waits in `relay_wait` for
///    `landed_items >= want` so blocking fence/value waits never hold
///    `submit lock` across GPU waits.
fn flight_pace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FLIGHT_PACE").is_some_and(|v| v == "1"))
}

fn resolve_late_most(explicit: Option<usize>, pace: bool) -> usize {
    explicit.unwrap_or(if pace { FLIGHT_PACE_LISTS } else { 256 }).max(1)
}

fn settle_now_releases_submit_lock(why: usize, relay_on: bool, pace: bool) -> bool {
    pace && relay_on && (why == WHY_FENCE || why == WHY_VALUE)
}

fn settle_snapshot_target(taken: u64, queued: usize) -> u64 {
    taken.saturating_add(queued as u64)
}

fn settle_target_reached(landed_items: u64, want: u64) -> bool {
    landed_items >= want
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
/// Whether `VICTORY_PRESENT_OVERLAP=1` was asked for (strictly OFF when unset).
pub(crate) fn present_overlap_asked() -> bool {
    sender::present_overlap_asked()
}

fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        resolve_late_most(
            std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()),
            flight_pace() || present_overlap_asked(),
        )
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared.
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<DeclRange>);

/// One declared range of a host copy (title addresses `[from, to)`), and
/// whether write marks cover every shader store into it (`marked`; only a
/// pipeline whose every stage's [`victory_shader::emit::MarkReport`] is
/// complete declares so). Unmarked ranges are compared in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DeclRange {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) marked: bool,
}

impl DeclRange {
    /// A range no mark covers.
    pub(crate) const fn unmarked(from: usize, to: usize) -> DeclRange {
        DeclRange { from, to, marked: false }
    }

    /// `(from, to)`.
    pub(crate) const fn span(&self) -> (usize, usize) {
        (self.from, self.to)
    }
}

/// The title memory a read-back of `Deferred::backs` writes when it lands
/// (as `read_backs` copies it, and `card_steps::writers` names it).
fn back_span(&(_, at, [row, rows, pitch]): &(ID3D12Resource, usize, [usize; 3])) -> (usize, usize) {
    (at, at + rows.saturating_sub(1) * pitch + row)
}

/// The spans of `ranges`, marks left out.
fn spans_of(ranges: &[DeclRange]) -> Vec<(usize, usize)> {
    ranges.iter().map(DeclRange::span).collect()
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Title-memory ranges its lists' read-backs write when it lands
    /// (`deferred().backs`), for `remap_wait` (looked at with no list lock).
    deferred_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<RecordedWrite>,
    /// Pooled command lists holding hoisted indirect clamps (`VICTORY_CLAMP_AHEAD=1`).
    hoist_lists: Vec<HoistList>,
    /// Published ([`sender::split_send`]): what the thread that sends it does.
    handoff: Option<Box<sender::Handoff>>,
}

/// What [`Host::submit`] took for copies in the card's memory, for
/// [`Host::card_record`].
struct CardTake {
    declared: Vec<Declared>,
    looked: Vec<crate::picked::Range>,
    sent_as: u64,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::shadow::DirtyRanges)>,
    /// Pieces to hash anew on the card, nothing sent up
    /// (`crate::shadow::card_rehash_only`).
    rehash_only: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    own: Option<send::Own>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    deferred_back_ranges: Vec<(usize, usize)>,
    /// Kept alive until the flight lands and drops (`VICTORY_CLAMP_AHEAD=1`).
    _hoist_lists: Vec<HoistList>,
}

/// One thing in the line of what waits for the card, in order.
// A flight is far larger than the other variants; boxing it would add an
// allocation per flight on the submission path, so it stays inline.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(RecordedWrite),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    target_frame: u64,
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`] and `VICTORY_REMAP_WAIT_TOUCHING` not `0`: all that
    /// the flights being landed may write, joined (`remap_wait::hand_taken`,
    /// just after the batch is taken); `None` until then, and when not
    /// worked out for the batch in hand.
    hand_written: Option<Vec<(usize, usize)>>,
    /// With `VICTORY_REMAP_FAST=1`: recycled buffer for `hand_written` so
    /// landings never heap-allocate inside `LINE`.
    hand_scratch: Option<Vec<(usize, usize)>>,
    /// With [`relay`]: items ever taken out of `line` by the thread that
    /// lands flights, and of them those whose landing is done (`remap_wait`
    /// waits for an item by its number, `taken` plus its place in `line`).
    taken: u64,
    landed_items: u64,
}

impl Line {
    /// Publishes whether `line` holds any queued item or an active landing for
    /// `VICTORY_REMAP_FAST=1`'s lock-free idle fast path.
    #[inline]
    fn publish_busy(&self) {
        if remap_wait::remap_fast() {
            LINE_BUSY.store((self.line.len() + usize::from(self.settling)) as u64, Ordering::Release);
        }
    }
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

/// `VICTORY_REMAP_FAST=1`: `line.line.len() + usize::from(line.settling)`,
/// updated under [`LINE`] with `Release` and read with `Acquire` after
/// `queue::remap_holds` so idle remaps skip `VIEWS` and `LINE` completely.
static LINE_BUSY: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn line_busy() -> bool {
    LINE_BUSY.load(Ordering::Acquire) != 0
}

static LINE: Mutex<Line> = Mutex::new(Line {
    target_frame: 0,
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    hand_written: None,
    hand_scratch: None,
    taken: 0,
    landed_items: 0,
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    let _wall = crate::cpu_counts::wall::span("relay lock");
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;
/// A page remap ([`land_before_remap`]), with the relay only: counted in
/// [`LATE_STATS`] as [`WHY_SYNC`] (as before it had a place of its own),
/// its time in [`LATE_WAITED`] in a place of its own.
const WHY_REMAP: usize = 11;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture); page remaps that waited for
/// flights which may write the pages ([`land_before_remap`]).
static LATE_STATS: [std::sync::atomic::AtomicU64; 19] = [const { std::sync::atomic::AtomicU64::new(0) }; 19];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places, [`WHY_REMAP`] the last).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` is already completely covered by an interval in
/// sorted, coalesced `ranges` (zero allocation).
fn covered_by(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return true;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 <= from && to <= r.1)
}

/// Fast-path [`join_ranges`] under `LINE` mutex (`VICTORY_PRESENT_OVERLAP=1`):
/// skips sorting and reallocation when every incoming range is already covered
/// by `ranges`.
fn join_ranges_fast(ranges: &mut Vec<(usize, usize)>, more: &[(usize, usize)]) {
    if more.is_empty() || more.iter().all(|&(from, to)| covered_by(ranges, from, to)) {
        return;
    }
    join_ranges(ranges, more.iter().copied());
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Drops empty intervals, sorts (when needed), and coalesces overlapping or
/// adjacent half-open ranges in place with zero heap allocations.
pub(super) fn join_ranges_in_place(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|&(from, to)| from < to);
    if ranges.len() <= 1 {
        return;
    }
    if !ranges.windows(2).all(|w| w[0] <= w[1]) {
        ranges.sort_unstable();
    }
    let mut w = 0usize;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= ranges[w].1 {
            if to > ranges[w].1 {
                ranges[w].1 = to;
            }
        } else {
            w += 1;
            ranges[w] = (from, to);
        }
    }
    ranges.truncate(w + 1);
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"));
    on && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC | WHY_REMAP => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
/// (`VICTORY_GPU_RO_PLAN=1`: not where they would touch title memory
/// read-only for the card alone, `crate::gpu_ro::plan_clears`.)
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len)
        && !fill_is_titles(src, len)
        && !crate::gpu_ro::plan_clears(src, len, |from, to| touches(written, from, to))
}

/// Whether they stop a title buffer copy, and if so whether by its source.
/// (A copy's source keeps the plain test, without `VICTORY_GPU_RO_PLAN`'s
/// exclusion: a copy done before a flight's write would leave the bytes from
/// before it in title memory at its destination, for good.)
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = touches(written, src, src + len) && !fill_is_titles(src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed)).then_some(WHY_READ)
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), *address, *address + *len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    stale_of(spans)
}

/// Of `spans` (a copy shaders may be writing, and the span of what a
/// submission refreshes of it), those [`stale_under_flights`] answers.
fn stale_of(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    (parts, lists)
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).map(|r| r.span()).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|w| (w.at, w.at + w.bytes)));
        written.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|w| w.at < address + bytes && address < w.at + w.bytes);
    matches!(last, Some(RecordedWrite { at, what: Written::Value(v), bytes: n, .. }) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    line.publish_busy();
    #[cfg(feature = "diagnostics")]
    crate::timeline::told("a signal goes behind the flights", fence, value);
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(w) => Some((&w.at, &w.what, &w.bytes)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// The number of the flight in the air whose bottom-of-pipe write meets
/// `wait` ([`late_met_known`]), for `two_queues`: the part behind the wait
/// goes to the card behind that flight, on the one queue; on a queue of its
/// own it would have to wait for it. `None`: memory meets it now, the
/// flight is being landed (the card has run it), or no flight's write does.
pub(crate) fn late_met_by(wait: &crate::list::ValueWait) -> Option<u64> {
    if !late() || wait.met() {
        return None;
    }
    let (address, bytes) = wait.place();
    let line = line();
    let mut flight = None;
    for item in &line.line {
        match item {
            Late::Run(f) => flight = Some(f.number),
            Late::Write(RecordedWrite { at, what: Written::Value(v), bytes: n, .. }) if *at == address && *n >= bytes && wait.holds_for(*v) => {
                return flight;
            }
            _ => {}
        }
    }
    None
}

/// Tiles were mapped on `queue`: counted for `two_queues` if it is the
/// host's direct queue.
pub(crate) fn tiles_mapped_on(queue: &ID3D12CommandQueue) {
    if two_queues::on() && host().is_some_and(|h| h.queue.as_raw() == queue.as_raw()) {
        two_queues::tiles_mapped();
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    if settle_now_releases_submit_lock(why, relay(), flight_pace()) {
        // Synchronize briefly with any in-flight `Host::submit` pushing into
        // `LINE`, snapshot the item count already in flight (or being landed),
        // then release `host.submitted` so `victory-submit` is never stalled
        // across the GPU/relay wait.
        let want = {
            let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let l = line();
            settle_snapshot_target(l.taken, l.line.len())
        };
        relay_wait(why, |l| settle_target_reached(l.landed_items, want));
        return;
    }
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// Whether flights that may write pages land before the pages are remapped
/// ([`land_before_remap`]; `VICTORY_LAND_BEFORE_REMAP=0` leaves it out, as
/// before it was there: the remap is made at once and such a flight lands
/// behind it). On by default, as in the fork it comes from; not run in the
/// game here, so the switch is there to tell what it changes.
fn lands_before_remap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BEFORE_REMAP").is_none_or(|v| v != "0"))
}

/// Title memory `[address, address + len)` is about to show other physical
/// pages: a queue's page-mapping copy, which the console runs behind the
/// work sent before it. Flights in the air ([`late`]) whose shaders may
/// write that memory land first, so that what they wrote goes to the pages
/// it was written to; landed after the remap, it went to the pages mapped
/// in their place (another resource's, which the title shows at other
/// addresses too). `VICTORY_LAND_BEFORE_REMAP=0` turns it off
/// ([`lands_before_remap`]).
///
/// Ported from Steenax6/VIctory-NVID 20315a5. From a thread of the title's
/// that holds none of our locks, as [`settle_for_fence`] is called; never
/// from the thread that lands flights, which it waits for.
///
/// Which flights are waited for: [`remap_wait`] (`VICTORY_REMAP_WAIT_TOUCHING`;
/// its `0`, the default, is the rule this always had: any landing under way,
/// or a flight in the line whose shader writes touch the pages). Locks: under
/// `count` and `1` first the views' lock (`crate::inplace`), let go; then
/// [`LINE`] (and its [`LINE_LANDED`] wait), released before the caller maps
/// the pages under `MAPPING` (`crate::watch::title_memory_remapping`).
///
/// `sources`: the title memory of the pool pages mapped there, asked for
/// only under `count` and `1`.
/// `queue`: the address of the queue the title asked on.
pub(crate) fn land_before_remap(address: u64, len: u64, queue: usize, sources: impl FnOnce() -> Vec<(usize, usize)>) {
    if !late() || len == 0 || !lands_before_remap() {
        return;
    }
    let (from, to) = (address as usize, address.saturating_add(len) as usize);
    remap_wait::before_remap(from, to, queue, sources);
}

/// Coalesced multi-batch [`land_before_remap`] for `VICTORY_REMAP_FAST=1`:
/// checks all modified destination sub-ranges and mapped pool sources of one
/// `CopyPageMappingsBatchX` call under a single `remap_holds`, `VIEWS`, and
/// `LINE` pass with zero per-call heap allocations.
pub(crate) fn land_before_remap_batch(
    queue: usize,
    batch_count: u64,
    fill_dests: impl FnOnce(&mut Vec<(usize, usize)>),
    fill_sources: impl FnOnce(&mut Vec<(usize, usize)>),
) {
    if !late() || batch_count == 0 || !lands_before_remap() {
        return;
    }
    remap_wait::before_remap_batch(queue, batch_count, fill_dests, fill_sources);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

#[cfg(test)]
#[test]
fn host_fence_completion_rejects_removed_device() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(6, 7));
    assert!(fence_reached(7, 7));
    assert!(fence_reached(8, 7));
}

/// Whether a fence's completed value shows `target` run. `u64::MAX` is not
/// a value the card reaches: it is what `GetCompletedValue` answers when the
/// device is gone.
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// How long a host fence may stay at the same value during a wait
/// (`VICTORY_FENCE_STALL_S=<seconds>`, default 60; `0`: for ever, as
/// before, with the warnings only). Measured: the hang of 2026-11-30 02:09
/// (bench ram-mi1) was the relay waiting with no timeout for a host fence
/// value the card never reached, card idle and device not removed; the
/// submitting thread then waited for the relay holding the submission lock
/// and the game froze for good with nothing in the log. A backlog can take
/// longer than the limit to drain. Each advance of the fence starts a new
/// interval. Work within one fence value is invisible to the wait.
fn fence_stall_s() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let limit = match std::env::var("VICTORY_FENCE_STALL_S") {
            Ok(v) => v.trim().parse().unwrap_or_else(|_| {
                tracing::warn!(value = %v, "VICTORY_FENCE_STALL_S is not a number of seconds: 60 is used");
                60
            }),
            Err(_) => 60,
        };
        tracing::info!(
            seconds = limit,
            "seconds without host fence progress before ending the run (VICTORY_FENCE_STALL_S; 0: never)"
        );
        limit
    })
}

/// What [`wait_host_fence`] does after one slice of its wait.
#[derive(Debug, PartialEq, Eq)]
enum FenceStep {
    /// The card has run the value: done, whether or not the event woke us
    /// (a wake with the value not reached is a stale one and waits on).
    Reached,
    /// The device is gone: report it.
    Removed,
    /// Waited [`fence_stall_s`] or more: report the stall.
    Stalled,
    /// Wait another slice, keeping this many timed-out seconds without progress.
    Wait(u64),
}

/// `idle_s` includes this slice if it timed out. An advance since the
/// previous observation resets that count, even on the deadline slice.
fn fence_step(previous: u64, completed: u64, target: u64, removed: bool, idle_s: u64, limit_s: u64) -> FenceStep {
    if fence_reached(completed, target) {
        FenceStep::Reached
    } else if removed || completed == u64::MAX {
        FenceStep::Removed
    } else if completed > previous {
        FenceStep::Wait(0)
    } else if limit_s > 0 && idle_s >= limit_s {
        FenceStep::Stalled
    } else {
        FenceStep::Wait(idle_s)
    }
}

/// Whether a wait at `step` writes the stall's evidence ([`stall::dump`]
/// says it once per stall): a lost device, the guard's end, or
/// [`stall::DUMP_AT_S`] seconds without progress.
fn dump_due_at(step: &FenceStep) -> bool {
    matches!(step, FenceStep::Removed | FenceStep::Stalled) || matches!(step, FenceStep::Wait(s) if *s >= stall::DUMP_AT_S)
}

#[cfg(test)]
#[test]
fn stall_evidence_due() {
    use FenceStep::*;
    assert!(!dump_due_at(&Reached));
    assert!(!dump_due_at(&Wait(stall::DUMP_AT_S - 1)) && !dump_due_at(&Wait(0)));
    assert!(dump_due_at(&Wait(stall::DUMP_AT_S)) && dump_due_at(&Wait(1_000_000)));
    assert!(dump_due_at(&Removed) && dump_due_at(&Stalled));
    // Progress on the last slice: the count starts again, no evidence.
    assert!(!dump_due_at(&fence_step(5, 6, 7, false, 30, 60)));
}

#[cfg(test)]
#[test]
fn fence_stall_step() {
    use FenceStep::*;
    // Reached, at once or late, wins over everything else.
    assert_eq!(fence_step(7, 7, 7, false, 0, 60), Reached);
    assert_eq!(fence_step(6, 9, 7, false, 120, 60), Reached);
    // A stale or early wake: not reached, not removed, under the limit.
    assert_eq!(fence_step(6, 6, 7, false, 0, 60), Wait(0));
    assert_eq!(fence_step(6, 6, 7, false, 59, 60), Wait(59));
    // The backlog advanced on the last slice. The new value gets the full limit.
    assert_eq!(fence_step(5, 6, 7, false, 60, 60), Wait(0));
    // A lost device, either way it shows.
    assert_eq!(fence_step(6, u64::MAX, 7, false, 0, 60), Removed);
    assert_eq!(fence_step(5, 6, 7, true, 60, 60), Removed);
    // The stall.
    assert_eq!(fence_step(6, 6, 7, false, 60, 60), Stalled);
    assert_eq!(fence_step(6, 6, 7, false, 61, 60), Stalled);
    // 0: for ever.
    assert_eq!(fence_step(6, 6, 7, false, 1_000_000, 0), Wait(1_000_000));
}

/// Waits for `target` on `fence` and reports what went wrong instead of
/// carrying on: a failed wait used to fall through to the landing step with
/// nothing run, settling flights off an unsent fence value, and a lost
/// device (a completed value of `u64::MAX`) made every wait pass at once.
/// Returns a registration error to the caller. Once registered, the wait
/// warns every five seconds without fence progress and ends the run after
/// [`fence_stall_s`] such seconds.
///
/// # Safety
///
/// The caller has exclusive use of `event` throughout the wait.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &'static str) -> windows::core::Result<()> {
    let _wall = crate::cpu_counts::wall::span(context);
    // SAFETY: the caller's fence and event, alive for the whole wait.
    unsafe { fence.SetEventOnCompletion(target, event)? };
    unsafe { wait_for_fence_value(fence, target, Some(event), context) };
    Ok(())
}

/// These callers can continue after a registration error, but their lists
/// and buffers must stay alive until the GPU reaches the submitted value.
/// The event has the same requirements as for [`wait_host_fence`].
pub(crate) unsafe fn wait_or_poll_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &'static str) {
    if let Err(e) = unsafe { wait_host_fence(fence, target, event, context) } {
        tracing::warn!(context, target, error = %e, "could not register the fence event; polling for completion");
        unsafe { wait_for_fence_value(fence, target, None, context) };
    }
}

/// If supplied, the event is already registered and exclusively held.
unsafe fn wait_for_fence_value(fence: &ID3D12Fence, target: u64, event: Option<HANDLE>, context: &str) {
    let mut previous = unsafe { fence.GetCompletedValue() };
    if event.is_none() && fence_reached(previous, target) {
        return;
    }
    // Seconds waited, as slices that timed out: unlike a clock, the wait's
    // timeout does not run on while the PC sleeps, so resuming from sleep
    // does not look like a stall.
    let mut idle_s = 0u64;
    loop {
        // SAFETY: as above.
        let status = match event {
            Some(event) => unsafe { WaitForSingleObject(event, 1000) },
            None => {
                std::thread::sleep(Duration::from_secs(1));
                WAIT_TIMEOUT
            }
        };
        if status != WAIT_OBJECT_0 && status != WAIT_TIMEOUT {
            fail(format_args!("{context}: fence wait failed: {status:?}"));
        }
        if status == WAIT_TIMEOUT {
            idle_s = idle_s.saturating_add(1);
        }
        let completed = unsafe { fence.GetCompletedValue() };
        if fence_reached(completed, target) {
            return;
        }
        // The keep-awake worker can also run on an offline replay device.
        // Query the fence's owner without initializing the game's host.
        let mut device: Option<ID3D12Device> = None;
        let _ = unsafe { fence.GetDevice(&mut device) };
        let removed = device.and_then(|d| unsafe { d.GetDeviceRemovedReason() }.err());
        let step = fence_step(previous, completed, target, removed.is_some(), idle_s, fence_stall_s());
        if dump_due_at(&step) {
            stall::dump(context, fence, completed, target, idle_s, removed.is_some());
        }
        match step {
            FenceStep::Reached => return,
            // `fail` names the removal reason.
            FenceStep::Removed => fail(format_args!(
                "{context}: fence {completed} did not reach {target}"
            )),
            FenceStep::Stalled => fail(format_args!(
                "{context}: host fence at {completed}, target {target}: no progress for {idle_s} s, device not removed (VICTORY_FENCE_STALL_S={}; 0 waits for ever)",
                fence_stall_s()
            )),
            FenceStep::Wait(seconds) => idle_s = seconds,
        }
        previous = completed;
        if status == WAIT_TIMEOUT && idle_s > 0 && idle_s.is_multiple_of(5) {
            // Not to wait on the line's lock as well.
            let line = LINE.try_lock().ok().map(|l| (l.line.len(), l.lists, l.target, l.settling));
            tracing::warn!(
                context,
                target,
                completed,
                ?line,
                "host fence: no progress for {idle_s} s (line: flights, lists, last target, settling)"
            );
        }
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    if !affinity::prefer_p_cores("victory-late-wait") {
        crate::cores::keep_on_fast_cores("victory-late-wait");
    }
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target));
        // SAFETY: our fence and event.
        unsafe { wait_host_fence(&host.fence, target, event, "late helper") }
            .unwrap_or_else(|e| fail(format_args!("late helper: SetEventOnCompletion({target}) failed: {e}")));
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Whether a panic in [`relay_worker`] or [`late_helper`] ends the
/// run with the host GPU failure report, as one on victory-submit does
/// (`VICTORY_RELAY_PANIC_FATAL=0`: the thread just ends, as before).
/// Measured: nothing ran differently, a panic is not seen in healthy runs;
/// found by reading (lock audit, F2): the relay marks the line settling
/// before it lands and clears it only at the end, so a panic between left
/// it settling and every wait for landings, the submitting thread's too,
/// stood for good with one "panic" line in the log. On by default since
/// the helper also delivers writes without the relay, and resets lists
/// and releases held resources in both modes. Losing it can strand a
/// polling title thread or starve later submissions.
fn relay_panic_fatal() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_PANIC_FATAL").is_none_or(|v| v != "0"))
}

fn run_late_worker(work: fn(), panic_message: &str) {
    if !relay_panic_fatal() {
        work();
    } else if std::panic::catch_unwind(work).is_err() {
        fail(format_args!("{panic_message}"));
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        let helper = || run_late_worker(late_helper, "the thread that settles and recycles submissions panicked (VICTORY_LATE_WAIT=1)");
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        // Read (and logged) here, not first at a stall.
        fence_stall_s();
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            flight_pace = flight_pace(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            let worker = || run_late_worker(relay_worker, "the thread that lands submissions panicked (VICTORY_RELAY=1)");
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
/// Whether it waited (`done` did not hold at once).
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) -> bool {
    let mut line = line();
    if done(&line) {
        return false;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[if why == WHY_REMAP { WHY_SYNC } else { why }].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    // (A remap's wait keeps the name it had before it had a place of its
    // own: the timelines are read by it.)
    let _wall = crate::cpu_counts::wall::span(match crate::cpu_counts::wall::latest().saturating_sub(line.target_frame) {
        0 => "relay latest current", 1 => "relay latest previous", _ => "relay latest older",
    });
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC | WHY_REMAP => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    let _overlap = crate::cpu_counts::wall::overlap();
    let target = line.target;
    crate::frame_trace::mark("relay.wait", target, why as u64);
    let mut said = false;
    while !done(&line) {
        if said {
            line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        // The timeout only names a long wait in the log: the relay owns the
        // flights and this never gives up ([`wait_host_fence`] ends a run
        // whose card has stalled).
        let left = std::time::Duration::from_secs(10).saturating_sub(waiting.elapsed());
        if left.is_zero() {
            said = true;
            tracing::warn!(
                why,
                flights = line.line.len(),
                lists = line.lists,
                target = line.target,
                settling = line.settling,
                "waited 10 s for the relay to land flights; still waiting"
            );
            continue;
        }
        line = LINE_LANDED.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(line);
    crate::frame_trace::mark("relay.resume", target, why as u64);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(WHY_REMAP)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
    true
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// With [`fetch_shrink`]: when `buffer`'s size was last needed.
    buffer_large_at: u64,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
    /// Double-buffered async copy-queue pre-fetch + scratch (`VICTORY_COMPARE_FETCH_FAST=1`).
    fast: Option<compare_fetch_fast::FastRelayFetch>,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::place_relay("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let fast = remap_wait::remap_fast();
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if compare_fetch_fast()
                    && let Some(pf) = fetch.as_mut().and_then(|f| f.fast.as_mut()).and_then(|ff| ff.prefetched.take())
                {
                    if let Some(drain_n) = compare_fetch_fast::match_prefetched_drain(
                        &line.line,
                        pf.first_flight_number,
                        pf.last_flight_number,
                        pf.item_count,
                        pf.flight_count,
                    ) {
                        if let Some(ff) = fetch.as_mut().and_then(|f| f.fast.as_mut()) {
                            ff.active_prefetch = Some(pf);
                        }
                        line.settling = true;
                        let items: Vec<Late> = line.line.drain(..drain_n).collect();
                        line.taken += drain_n as u64;
                        if fast {
                            line.in_hand.clear();
                            line.in_hand.extend(items.iter().filter_map(|l| match l {
                                Late::Write(w) => Some((w.at, w.what, w.bytes)),
                                _ => None,
                            }));
                            let mut hand = line.hand_scratch.take().unwrap_or_default();
                            remap_wait::fill_item_writes(&items, &mut hand);
                            line.hand_written = Some(hand);
                            line.publish_busy();
                        } else {
                            line.in_hand = items
                                .iter()
                                .filter_map(|l| match l {
                                    Late::Write(w) => Some((w.at, w.what, w.bytes)),
                                    _ => None,
                                })
                                .collect();
                            if relay_hitch_fix() {
                                line.hand_written = Some(remap_wait::compute_item_writes(&items));
                            }
                        }
                        if card_steps::stage() > 0 {
                            line.landing = card_steps::writers(&items);
                        }
                        break Ok(items);
                    }
                    // Defensive fallback: wait for the orphaned prefetch slot outside `LINE`.
                    drop(line);
                    if let Some(f) = fetch.as_mut() {
                        // SAFETY: relay thread owns `f.fence` and `f.event`.
                        let _ = unsafe {
                            compare_fetch_fast::wait_fetch_fence_fast(&f.fence, pf.fence_val, f.event, "relay prefetch discard")
                        };
                        if let Some(ff) = f.fast.as_mut() {
                            ff.slot_fence[pf.slot] = 0;
                        }
                    }
                    line = crate::host::line();
                    continue;
                }
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let (n, first_fence) = if compare_fetch_fast() {
                    compare_fetch_fast::landable_items(&line.line, completed)
                } else if fast || present_overlap_asked() {
                    let n = landable_late(&line.line, completed);
                    let first = if n == 0 {
                        match line.line.first() {
                            Some(Late::Run(flight)) => flight.fence,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    (n, first)
                } else {
                    let fences: Vec<Option<u64>> = line
                        .line
                        .iter()
                        .map(|l| match l {
                            Late::Run(flight) => Some(flight.fence),
                            _ => None,
                        })
                        .collect();
                    let n = landable(&fences, completed);
                    let first = if n == 0 { fences[0].unwrap_or(0) } else { 0 };
                    (n, first)
                };
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(first_fence);
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.taken += n as u64;
                if fast {
                    line.in_hand.clear();
                    line.in_hand.extend(items.iter().filter_map(|l| match l {
                        Late::Write(w) => Some((w.at, w.what, w.bytes)),
                        _ => None,
                    }));
                    let mut hand = line.hand_scratch.take().unwrap_or_default();
                    remap_wait::fill_item_writes(&items, &mut hand);
                    line.hand_written = Some(hand);
                    line.publish_busy();
                } else {
                    line.in_hand = items
                        .iter()
                        .filter_map(|l| match l {
                            Late::Write(w) => Some((w.at, w.what, w.bytes)),
                            _ => None,
                        })
                        .collect();
                    if relay_hitch_fix() {
                        line.hand_written = Some(remap_wait::compute_item_writes(&items));
                    }
                }
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => {
                if !fast {
                    remap_wait::hand_taken(&items);
                }
                host.relay_land(items, &mut fetch)
            }
            Err(target) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                let _event = crate::cpu_counts::wall::relay_event();
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("relay.fence.begin", target, 0);
                }
                unsafe { wait_host_fence(&host.fence, target, event, "relay") }
                    .unwrap_or_else(|e| fail(format_args!("relay: SetEventOnCompletion({target}) failed: {e}")));
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("relay.fence.end", target, 0);
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().map(DeclRange::span));
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = if crate::safecopy::copies_mt() {
                land::jobs_mt(&cut, land::land_threads_count())
            } else {
                land::jobs(&cut)
            };
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// Retired COM resources and excess landing buffers dropped off `victory-relay`
/// after `LINE_LANDED` waiters have already woken (`VICTORY_REMAP_FAST=1`).
struct RemapBuryBatch {
    retired: Vec<Retired>,
    excess_sends: Vec<send::Memory>,
    deferred_owns: Vec<Deferred>,
}

// SAFETY: `Retired` and `send::Memory` are `Send`; `Deferred` holds
// free-threaded D3D12 COM objects, `Arc`s, and `Send` pool handles (same as
// `card_steps::Own`).
unsafe impl Send for RemapBuryBatch {}

impl RemapBuryBatch {
    fn is_empty(&self) -> bool {
        self.retired.is_empty() && self.excess_sends.is_empty() && self.deferred_owns.is_empty()
    }
}

struct RemapBuryPool {
    queue: Mutex<std::collections::VecDeque<RemapBuryBatch>>,
    ready: std::sync::Condvar,
}

fn remap_bury_pool() -> Option<&'static RemapBuryPool> {
    static POOL: OnceLock<Option<&'static RemapBuryPool>> = OnceLock::new();
    *POOL.get_or_init(|| {
        let pool: &'static RemapBuryPool = Box::leak(Box::new(RemapBuryPool {
            queue: Mutex::new(std::collections::VecDeque::new()),
            ready: std::sync::Condvar::new(),
        }));
        std::thread::Builder::new()
            .name("victory-remap-bury".into())
            .spawn(move || {
                crate::cores::keep_off_the_frames_cores("victory-remap-bury");
                {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: lowers priority of this background drop thread only.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                }
                loop {
                    let batch = {
                        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = pool.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front()
                    };
                    drop(batch);
                }
            })
            .ok()
            .map(|_| pool)
    })
}

fn remap_bury_enqueue(batch: RemapBuryBatch) {
    const MAX_PENDING_BATCHES: usize = 32;
    if batch.is_empty() {
        return;
    }
    if let Some(pool) = remap_bury_pool() {
        let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < MAX_PENDING_BATCHES {
            q.push_back(batch);
            pool.ready.notify_one();
            return;
        }
    }
    drop(batch);
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    tracing::info!(drains = COMPARE_DRAINS.load(Ordering::Relaxed),
        blocked_ms = COMPARE_WAIT_US.load(Ordering::Relaxed) as f64 / 1000.0,
        high_water_bytes = COMPARE_HIGH_BYTES.load(Ordering::Relaxed), "compare result room totals");
    sender::log(frames);
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1} (pages remapped under flights' writes {:.1}), the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[18],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w = long_frames::SETTLES.drain(&LATE_WAITED, long_frames::enabled()).map(|us| us as f64 / 1000.0 / frames);
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms \
             (of it pages remapped {:.1}), \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC] + w[WHY_REMAP],
            w[WHY_REMAP],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    remap_wait::log(frames);
    if relay() {
        let r = long_frames::RELAY.drain(&RELAY_STATS, long_frames::enabled()).map(|v| v as f64 / frames);
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let constants = place::CONSTANTS.swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out \
             of what shaders wrote; {:.2} copies into textures out of what shaders wrote; {:.1} constants read in place",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
            constants,
        );
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

pub(crate) mod affinity;
pub(crate) mod aside;
pub(crate) mod awake;
pub(crate) mod card_spare;
mod card_steps;
mod compare_plan;
pub(crate) mod card_times;
#[cfg(feature = "diagnostics")]
pub(crate) mod indirects;
mod font;
pub(crate) mod hdr;
mod menu;
pub use menu::{MenuPadButton, push_pad_button as push_menu_pad_button};
pub(crate) mod vfg;
mod panel;
pub(crate) mod quiet;
mod ask_ahead;
mod place;
pub(crate) mod remap_wait;
/// Reclaims idle host spares (scratch chunks, send buffers, upload spares,
/// snapshot pool) before retrying a failing `VirtualAlloc(MEM_COMMIT)` or
/// send upload allocation.
pub(crate) fn reclaim_for_commit() -> u64 {
    let mut freed = trim_spare_chunks_all();
    freed = freed.saturating_add(send::trim_all());
    let mut up_freed = Vec::new();
    let mut up_bytes = 0u64;
    for spare in &UPLOAD_SPARE {
        let mut s = spare.lock().unwrap_or_else(|e| e.into_inner());
        up_bytes = up_bytes.saturating_add(s.bytes);
        s.bytes = 0;
        s.low = 0;
        up_freed.extend(std::mem::take(&mut s.kept));
    }
    drop(up_freed);
    freed = freed.saturating_add(up_bytes);
    freed = freed.saturating_add(crate::shadow::trim_snapshot_pool_to(0));
    freed
}

mod send;
pub(crate) use send::{goes_as_words, words_under};

/// Whether submissions send card-copy bytes through their own snapshot memory
/// (`VICTORY_SEND_OWN`, on by default).
pub(crate) fn own_sends() -> bool {
    send::own()
}
mod sender;
mod sends;
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
pub(crate) mod stall;
pub(crate) mod sweeper;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod last_file;
pub(crate) mod long_frames;
pub(crate) mod two_queues;
pub(crate) mod upcheck;
mod upq;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

pub mod adapter;
pub(crate) mod ccd;

#[cfg(test)]
mod late_tests;

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice. A range
/// declared both marked and unmarked is one range, unmarked.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    type Seen = std::collections::HashMap<(usize, usize, usize), (usize, usize), std::hash::BuildHasherDefault<AddressHash>>;
    fn collect_into(runs: &[&HostList], places: &mut ByCopy<usize>, seen: &mut Seen, skip_clean: bool) -> Vec<Declared> {
        places.clear();
        seen.clear();
        let mut back: Vec<Declared> = Vec::new();
        for list in runs {
            let deferred = list.deferred();
            if skip_clean && !deferred.has_step_flag(STEP_GPU_WRITE) {
                continue;
            }
            for step in &deferred.copies {
                if let Step::GpuWrite(shadow, address, len, marked) = step {
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    match seen.entry((key, *address, *len)) {
                        std::collections::hash_map::Entry::Occupied(at) => {
                            let (i, j) = *at.get();
                            back[i].1[j].marked &= *marked;
                        }
                        std::collections::hash_map::Entry::Vacant(at) => {
                            let i = *places.entry(key).or_insert_with(|| {
                                back.push((shadow.clone(), Vec::new()));
                                back.len() - 1
                            });
                            at.insert((i, back[i].1.len()));
                            back[i].1.push(DeclRange { from: *address, to: *address + *len, marked: *marked });
                        }
                    }
                }
            }
        }
        places.clear();
        seen.clear();
        back
    }
    let steps_fast = submit_steps_fast();
    if fast_alloc() || steps_fast {
        thread_local! {
            static SCRATCH: std::cell::RefCell<(ByCopy<usize>, Seen)> = Default::default();
        }
        return SCRATCH.with_borrow_mut(|(places, seen)| collect_into(runs, places, seen, steps_fast));
    }
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen: Seen = Default::default();
    collect_into(runs, &mut places, &mut seen, false)
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
                crate::watch::landed_range(*at, (*rows).saturating_sub(1) * pitch + row);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = spans_of(declared);
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(&spans_of(declared));
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(&spans_of(declared));
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = spans_of(declared);
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(&spans_of(declared));
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => {
                PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                Some(prelude)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = Mutex::new(None);
            if !lazy_prelude() {
                *prelude.lock().unwrap_or_else(|e| e.into_inner()) = self.make_prelude().map(|p| (p, now_ms()));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                quiet_waits: quiet::QuietWaits::new(),
                allocator: Mutex::new((allocator, now_ms())),
                list,
                trace_draws: Default::default(),
                deferred: Mutex::default(),
                refresh_spans: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                has_writing_twins: std::sync::atomic::AtomicBool::new(false),
                alias_writes: Mutex::default(),
                has_prelude_uploads: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                budget_zeroed_fast: std::sync::atomic::AtomicBool::new(false),
                budget_gpu_fast: std::sync::atomic::AtomicU64::new(0),
                indirect_readable_fast: std::sync::atomic::AtomicUsize::new(0),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                recording_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                state_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                indirect_run: Mutex::default(),
                holding: std::sync::atomic::AtomicBool::new(false),
                has_placed: std::sync::atomic::AtomicBool::new(false),
                buffer_written: std::sync::atomic::AtomicBool::new(false),
                upscale: std::sync::atomic::AtomicU64::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                left_open: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
                _alive: Counted::new(),
                card_times: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        let target = state.0 + 1;
        // SAFETY: our queue and the clock's fence.
        if unsafe { self.queue.Signal(&clock.fence, target) }.is_err() {
            return;
        }
        state.0 = target;
        last_file::signalled(last_file::Fence::CardClock, &clock.fence, target);
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let requested = compare_plane_bytes(std::env::var("VICTORY_COMPARE_ROOM_KB").ok().as_deref());
        let (capacity, (differs, data)) = allocate_compare_buffer(requested, |size| self.shared_buffer(size))
            .ok_or_else(windows::core::Error::empty)?;
        let mut code: Option<ID3DBlob> = None;
        let source = compare_source(capacity);
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        tracing::info!(trigger_kib = capacity / 2048, result_bytes = capacity, resource_bytes = 2 * capacity, "compare result room");
        name(&differs, || "card compare results".into());
        // MARKS: write marks' one buffer, the shaders' and the compare's.
        let marks_gpu = match crate::write_marks::marks_gpu_of(self) {
            0 => return Err(windows::core::Error::empty()),
            at => at,
        };
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, capacity),
                fetched: None,
                fetched_large_at: 0,
                ring: CompareRing::new(u32::try_from(capacity / 4).unwrap_or(u32::MAX)),
                marks_gpu,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(&self, declared: &[Declared], picked: &crate::picked::Ranges, flown: bool) -> Option<CardPlan> {
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let take = self.card_take(declared, picked, order.as_deref_mut())?;
        self.card_record(take, order, flown)
    }

    /// [`Host::card_before`]'s first half: what changed on the copies' CPU
    /// sides is taken, numbered with `order` (the order of the queue, which
    /// the caller holds), with its bytes as they are now ([`send`]); copies
    /// declared for the first time get the buffers of their hashes.
    fn card_take(&self, declared: &[Declared], picked: &crate::picked::Ranges, order: Option<&mut u64>) -> Option<CardTake> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).cloned().collect();
        let sent_as = match order {
            Some(order) => {
                *order += 1;
                *order
            }
            None => 0,
        };
        // With `VICTORY_NO_MIRROR=1`, revive any mirrorless `declared` or
        // `looked` copy BEFORE `card_dirty(sent_as)` drains dirty ranges so its
        // full baseline `(0, len)` is sent in THIS submission ahead of its
        // shaders and `card_make_before` hash pass.
        if crate::shadow::no_mirror() {
            for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
                shadow.note_shader_write();
            }
        }
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = if compare_fetch_fast() {
            crate::shadow::card_dirty_fast(sent_as)
        } else {
            crate::shadow::card_dirty(sent_as)
        };
        // Pieces to hash anew on the card only (`same_rehash` in shadow.rs).
        let rehash_only = crate::shadow::card_rehash_only();
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() && rehash_only.is_empty() {
            return None;
        }
        // (Not under CARD_WORK's lock, which the thread that sends holds while
        // it records: the work is made once, before any copy is the card's.)
        if !self.card_ready() {
            return None;
        }
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole; its own apart from any record, which
        // asks more than once whether a copy has them.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(sender::hashes_apart, |size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), crate::shadow::DirtyRanges::empty()));
                }
            }
        }
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() {
            send::take(self, &dirty)
        } else {
            None
        };
        taking.end();
        Some(CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            rehash_only,
            whole,
            own,
        })
    }

    /// [`Host::card_before`]'s second half: the list that sends what was
    /// taken goes to the queue (`order`, if held, is let go once it is
    /// there), and the compare of the declared ranges is recorded.
    fn card_record(&self, take: CardTake, order: Option<std::sync::MutexGuard<'_, u64>>, flown: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        let CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            rehash_only,
            whole,
            own,
        } = take;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        if crate::frame_trace::detailed() {
            crate::frame_trace::mark("record.locked", sent_as, 0);
        }
        let work = work.as_mut()?;
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut upload_slot = None;
        if !dirty.is_empty() || !rehash_only.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // (`VICTORY_CARD_TIMES=1`: the whole list is one kind; the count
            // is of its copies and passes.)
            let mut times = card_times::Stamps::default();
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    times.kind(list, card_times::Kind::SendSync, 0);
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        // Only the private snapshot is immutable for the entire
                        // asynchronous transfer. Keep shared staging on DIRECT.
                        // (Sends in more than one chunk stay there.)
                        if upq::on()
                            && looks.is_none()
                            && let Some((source, used)) = own.source()
                            && upq::wants(used)
                        {
                            upload_slot = upq::send(self, &self.queue, source, used);
                            if upload_slot.is_none() && used != 0 {
                                upq::fallback();
                            }
                        }
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            upload_slot.as_ref().and_then(upq::Slot::bounce));
                    }
                    let fast = crate::safecopy::fast_copies();
                    let mt = crate::safecopy::copies_mt();
                    let v2_copies = submit_v2_copies();
                    let cf_fast = compare_fetch_fast();
                    for (dirty_idx, (shadow, ranges)) in dirty.iter().enumerate() {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() {
                            if let Some(staging) = staging {
                                for &(a, b) in ranges.as_slice() {
                                    times.kind(list, card_times::Kind::SendSync, 0);
                                    list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                                }
                            } else if !ranges.is_empty() {
                                fail(format_args!(
                                    "VICTORY_NO_MIRROR: send::take failed (out of upload memory) for lazy card copy {:#x}+{} ({} dirty ranges)",
                                    shadow.span().0,
                                    shadow.span().1,
                                    ranges.len()
                                ));
                            }
                        }
                        let bytes: u64 = if fast || mt || v2_copies || cf_fast {
                            own.as_ref()
                                .and_then(|o| o.copy_bytes(dirty_idx))
                                .unwrap_or_else(|| ranges.iter().map(|&(a, b)| (b - a) as u64).sum())
                        } else {
                            ranges.iter().map(|&(a, b)| (b - a) as u64).sum()
                        };
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    let need_rehash = !cf_fast
                        || !rehash_only.is_empty()
                        || dirty.iter().any(|(shadow, _)| shadow.card_has_before());
                    if need_rehash {
                        let bound = bind_compare(list, &work.root, &work.pso, compare_marks_gpu(work));
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        for (shadow, ranges) in &dirty {
                            let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                                continue;
                            };
                            // No twin (it cost the card the copy's size again,
                            // 399 MB in run 75): `before` holds a 128-bit hash
                            // of each 64 KiB piece. The pieces just sent up are
                            // hashed again, all of them the first time; the
                            // compare after the lists hashes the declared
                            // pieces and flags those whose hash is another.
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            let joins = rehash_runs() || own.is_some();
                            let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                                vec![shadow.card_run(0, usize::MAX)]
                            } else if mt && joins {
                                crate::shadow::card_runs_sorted_mt(shadow, ranges)
                            } else if (fast || v2_copies || cf_fast) && joins {
                                // Single-threaded O(N) on `victory-send` so sender recording
                                // never contends on `each_under` with `victory-submit`.
                                crate::shadow::card_runs_sorted(shadow, ranges)
                            } else {
                                // (In order: the next of the same piece, of the
                                // tens of thousands there are, says nothing.)
                                let mut runs: Vec<crate::shadow::CardSpan> = Vec::new();
                                for run in ranges.iter().map(|&(a, b)| shadow.card_run(a, b)) {
                                    match runs.last_mut() {
                                        Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                        _ => runs.push(run),
                                    }
                                }
                                // The same pieces in fewer passes (`rehash_runs`).
                                if joins { crate::shadow::joined_piece_runs(runs) } else { runs }
                            };
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                            // Hashed anew (mode 0): their stored hashes are their bytes'.
                            compare_plan::sure_again(shadow, runs.iter().map(|r| (r.first, r.pieces)));
                            for run in runs {
                                times.kind(list, card_times::Kind::SendSync, 0);
                                card_pass(&bound, &run, size as u32, 0, 0, crate::write_marks::KIND_FULL, 0);
                            }
                        }
                        // After the passes above (a piece may be in both): what was
                        // fetched the same as the CPU's side, hashed as it is.
                        if !rehash_only.is_empty() {
                            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(None),
                                    }),
                                },
                            }]);
                        }
                        for (shadow, ranges) in &rehash_only {
                            let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                                continue;
                            };
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            let runs = crate::shadow::joined_piece_runs(ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect());
                            compare_plan::sure_again(shadow, runs.iter().map(|r| (r.first, r.pieces)));
                            for run in runs {
                                card_pass(&bound, &run, size as u32, 0, 0, crate::write_marks::KIND_FULL, 0);
                            }
                        }
                    }
                    times.close(list);
                    list.Close()?;
                    if crate::frame_trace::detailed() {
                        crate::frame_trace::mark("record.execute", sent_as, 0);
                    }
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    if crate::frame_trace::detailed() {
                        crate::frame_trace::mark("record.executed", sent_as, 0);
                    }
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            // Ahead of this submission's lists, on its queue, under its lock.
            card_times::unsent(times);
            used.push((false, sync));
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            runs: Vec::new(),
            counted: false,
            check: None,
            // (The copies hashed only stay alive until the card ran it too.)
            _synced: dirty
                .into_iter()
                .map(|(shadow, _)| shadow)
                .chain(rehash_only.into_iter().map(|(shadow, _)| shadow))
                .collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            upload_slot,
            ring_id: 0,
        };
        // Declared ranges fetched without a compare whose hashes the relay's
        // compare would have stored (see `compare_full_rehash`).
        let rehashed = |r: &CardRange| flown && !r.compared && !r.picked && compare_full_rehash() && r.shadow.card_has_before();
        // What is fetched (each byte once, as the copy-back joins the
        // declared ranges) apart from what is compared (each piece once).
        // The results go into the FIFO ring's next contiguous free window.
        // Write marks: honoured (VICTORY_MARKS_HONOUR) or counted (CHECK),
        // one answer for the whole plan; neither without the marks' buffer.
        let marks = crate::write_marks::marks_gpu() != 0;
        let (honour, counting) = (marks && crate::write_marks::honour(), marks && crate::write_marks::check());
        plan.counted = counting;
        let (start, limit) = work.ring.next_window();
        let end;
        (plan.ranges, plan.runs, end) = if compare_fetch_fast() {
            compare_plan::card_plan_fast(&declared, &looked, start, limit, flown, honour || counting, rehashed)
        } else {
            compare_plan::card_plan(&declared, &looked, start, limit, flown, honour || counting, rehashed)
        };
        plan.ring_id = work.ring.commit(start, end);
        let occupied = u64::from(work.ring.live_dwords()) * 4;
        // All cursor updates hold CARD_WORK. Avoid a locked RMW per plan.
        if occupied > COMPARE_HIGH_BYTES.load(Ordering::Relaxed) {
            COMPARE_HIGH_BYTES.store(occupied, Ordering::Relaxed);
        }
        if plan.ranges.iter().any(|r| r.compared || rehashed(r)) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            let mut times = card_times::Stamps::default();
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    times.kind(list, card_times::Kind::Compare, 0);
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let bound = bind_compare(list, &work.root, &work.pso, compare_marks_gpu(work));
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    let mut last_bound = (0u64, 0u64);
                    // The marks a pass keeps: while write marks have their
                    // buffer, those of the copies that have marks.
                    let flags = (if honour { compare_plan::SKIP } else { 0 }) | (if counting { compare_plan::COUNT } else { 0 });
                    for run in &plan.runs {
                        let (Some(before_gpu), size) = (run.shadow.card_before_gpu(), run.shadow.card_hash_size()) else {
                            continue;
                        };
                        let buf_gpu = run.shadow.buffer_gpu();
                        if last_bound != (buf_gpu, before_gpu) {
                            list.SetComputeRootShaderResourceView(1, buf_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            last_bound = (buf_gpu, before_gpu);
                        }
                        // (What is only looked at keeps its hashes, mode 1:
                        // what changed there is the next declared range's to
                        // land.)
                        times.kind(list, card_times::Kind::Compare, 0);
                        let span = crate::shadow::CardSpan {
                            from: 0,
                            to: 0,
                            first: run.first,
                            pieces: run.pieces,
                            skew: compare_plan::skew_of(&run.shadow),
                        };
                        let mark_base = if marks { run.shadow.mark_base().unwrap_or(0) } else { 0 };
                        let kind = if mark_base != 0 { run.kind | flags } else { crate::write_marks::KIND_FULL };
                        card_pass(&bound, &span, size as u32, run.at, run.mode, kind, mark_base);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // Their hashes stored (mode 0 writes no result), once every
                    // compare above has read the hashes: a compared range may
                    // share its first or last piece with one of these.
                    if plan.ranges.iter().any(|r| rehashed(r)) {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        }]);
                    }
                    for r in plan.ranges.iter().filter(|r| rehashed(r)) {
                        let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        let buf_gpu = r.shadow.buffer_gpu();
                        if last_bound != (buf_gpu, before_gpu) {
                            list.SetComputeRootShaderResourceView(1, buf_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            last_bound = (buf_gpu, before_gpu);
                        }
                        card_pass(&bound, &r.span, size as u32, 0, 0, crate::write_marks::KIND_FULL, 0);
                        CARD_FULL_REHASHED.fetch_add(1, Ordering::Relaxed);
                    }
                    // Complete `marks.Store(0)` and `hashes.Store4` UAV writes
                    // before the next submission's shaders (`marks.Store(1)`) or
                    // mode-0 rehash passes can overlap across `ExecuteCommandLists`.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    times.close(list);
                    list.Close()?;
                    list.cast()
                })()
            };
            // Behind this submission's lists, under its lock.
            card_times::unsent(times);
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        Some(plan)
    }

    /// With [`relay`]: whether the compare-result ring is low on contiguous
    /// free space or over half full with live in-flight plans, requiring a
    /// drain before planning more compares.
    fn card_results_low(&self) -> bool {
        let state = CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|work| (work.ring.is_low(), u64::from(work.ring.live_dwords()) * 4, work.differs.2));
        state.is_some_and(|(low, bytes, capacity)| {
            if low && crate::frame_trace::detailed() {
                crate::frame_trace::mark("compare.low", capacity, bytes);
            }
            low
        })
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists and ring span are free for the next plan.
    fn card_done(&self, plan: CardPlan) {
        if let Some(slot) = plan.upload_slot {
            upq::give_back(slot);
        }
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.ring.retire(plan.ring_id, relay());
    }

    /// As [`Host::card_done`], returning excess upload [`send::Memory`] buffers
    /// into `excess_sends` instead of dropping them inside `SPARE`'s lock or
    /// before waking `LINE_LANDED` (`VICTORY_RELAY_HITCH_FIX=1` or `VICTORY_REMAP_FAST=1`).
    fn card_done_deferred(&self, plan: CardPlan, excess_sends: &mut Vec<send::Memory>) {
        if let Some(slot) = plan.upload_slot {
            upq::give_back(slot);
        }
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back_deferred(memory, excess_sends);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.ring.retire(plan.ring_id, relay());
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let copying = if relay_copy() { self.relay_copying() } else { None };
        let (list, queue) = match copying {
            Some((list, queue)) => (list.clone(), Some(queue.clone())),
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                buffer_large_at: 0,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
                fast: None,
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        if compare_fetch_fast() {
            return self.relay_card_back_fast(plans, fetch, meanwhile);
        }
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        if let Some((results, states_at)) = differs {
            // Write marks' CHECK, from the same results (its state words above them).
            // SAFETY: as below; the mapping is twice the results.
            unsafe { compare_plan::count_back(plans.iter().map(|p| p.0), results as *const u32, states_at) };
        }
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let fast = crate::safecopy::fast_copies() || crate::safecopy::copies_mt();
            let mut seen: FastSet<(usize, usize, usize)> = Default::default();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                plan.check_gpu_ro(differs);
                let fetched = if fast {
                    let mut wanted_pieces: Vec<(usize, u32)> = Vec::new();
                    for r in plan.ranges.iter().filter(|r| !r.picked) {
                        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        let id = r.shadow.id();
                        for p in 0..r.span.pieces {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                            let wanted = suspects.map_or(flagged, |s| s.wanted((id, r.span.first + p), flagged));
                            if wanted {
                                wanted_pieces.push((copy, r.span.first + p));
                            }
                        }
                    }
                    wanted_pieces.sort_unstable();
                    wanted_pieces.dedup();
                    wanted_pieces
                } else {
                    let flags: Vec<(usize, u32, bool)> = plan
                        .ranges
                        .iter()
                        .filter(|r| !r.picked)
                        .flat_map(|r| {
                            (0..r.span.pieces).map(move |p| {
                                let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                                let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                                (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, wanted)
                            })
                        })
                        .collect();
                    flagged_pieces(&flags)
                };
                if fast && fetched.is_empty() {
                    for r in plan.ranges.iter().filter(|r| !r.picked) {
                        if upcheck::on() {
                            upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                        }
                        crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                    }
                    continue;
                }
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    if fast {
                        let start = fetched.partition_point(|&entry| entry < (copy, r.span.first));
                        let end_piece = r.span.first + r.span.pieces;
                        for &(c, piece) in &fetched[start..] {
                            if c != copy || piece >= end_piece {
                                break;
                            }
                            let p = piece - r.span.first;
                            let (lo, hi) = r.shadow.card_piece(&r.span, p);
                            if lo < hi && !seen.contains(&(copy, lo, hi)) {
                                let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                    land::count(land::stat::HAD, 1);
                                    land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                    if land::skip_on() {
                                        continue;
                                    }
                                }
                                if upcheck::on() {
                                    upcheck::fetched(r.shadow.id(), lo);
                                }
                                seen.insert((copy, lo, hi));
                                pieces.push((r.shadow.clone(), lo, hi, total));
                                total += (hi - lo) as u64;
                            }
                        }
                    } else {
                        for p in 0..r.span.pieces {
                            if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                                continue;
                            }
                            let (lo, hi) = r.shadow.card_piece(&r.span, p);
                            if lo < hi && !seen.contains(&(copy, lo, hi)) {
                                let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                    land::count(land::stat::HAD, 1);
                                    land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                    if land::skip_on() {
                                        continue;
                                    }
                                }
                                if upcheck::on() {
                                    upcheck::fetched(r.shadow.id(), lo);
                                }
                                seen.insert((copy, lo, hi));
                                pieces.push((r.shadow.clone(), lo, hi, total));
                                total += (hi - lo) as u64;
                            }
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if fetch_shrink()
            && let Some(f) = fetch.as_mut()
        {
            // On this relay thread, which waited for the last fetch into it
            // and merged out of it before coming back here.
            shrink_fetch(self, &mut f.buffer, &mut f.buffer_large_at, total);
        }
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to and each
            // is on it (a published one is numbered before it is sent).
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) || sender::ever_split() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        // (`VICTORY_CARD_TIMES=1`: timed on the drawing queue only.)
        let mut times = card_times::Stamps::default();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let fetch_copies = check.as_ref().map_or(&pieces, |c| &c.copies);
                if crate::safecopy::fast_copies() || crate::safecopy::copies_mt() {
                    let mut i = 0;
                    while i < fetch_copies.len() {
                        let (ref shadow, lo, mut hi, at) = fetch_copies[i];
                        let mut end_at = at + (hi - lo) as u64;
                        let mut j = i + 1;
                        while j < fetch_copies.len()
                            && std::sync::Arc::ptr_eq(shadow, &fetch_copies[j].0)
                            && fetch_copies[j].1 == hi
                            && fetch_copies[j].3 == end_at
                        {
                            hi = fetch_copies[j].2;
                            end_at = at + (hi - lo) as u64;
                            j += 1;
                        }
                        if copy_queue.is_none() {
                            times.kind(&list, card_times::Kind::LandingFetch, 0);
                        }
                        list.CopyBufferRegion(&buffer, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                        i = j;
                    }
                } else {
                    for (shadow, lo, hi, at) in fetch_copies {
                        if copy_queue.is_none() {
                            times.kind(&list, card_times::Kind::LandingFetch, 0);
                        }
                        list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                    }
                }
                times.close(&list);
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    last_file::sent(last_file::Queue::Copy, last_file::Fence::RelayFetch, &fence, sent, last_file::Held { lists: 1, ..Default::default() });
                    meanwhile();
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    // Checked: a lost device or a stalled queue is reported,
                    // not merged from an unrun copy.
                    wait_host_fence(&fence, sent, event, "relay fetch (copy queue)")?;
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                last_file::sent(last_file::Queue::Direct, last_file::Fence::RelayFetch, &fence, sent, last_file::Held { lists: 1, ..Default::default() });
                meanwhile();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                wait_host_fence(&fence, sent, event, "relay fetch")?;
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        // Its run was waited for above.
        card_times::waited(times);
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = if crate::safecopy::copies_mt() {
                land::jobs_mt(&titles, land::land_threads_count())
            } else {
                land::jobs(&titles)
            };
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        crate::fence::waits::landing();
        let landing = std::time::Instant::now();
        let batch = if crate::frame_trace::enabled() {
            items.iter().find_map(|item| match item { Late::Run(f) => Some(f.fence), _ => None }).unwrap_or(0)
        } else { 0 };
        crate::frame_trace::mark("land.plan", batch, 0);
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                crate::frame_trace::mark("land.card", batch, 0);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                crate::frame_trace::mark("land.pc", batch, 0);
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                crate::frame_trace::mark("land.ranges", batch, 0);
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(&spans_of(ranges));
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                if compare_fetch_fast() {
                    self.try_prefetch_next_relay(fetch);
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        crate::frame_trace::mark("land.tell", batch, 0);
        stage.next("landing: read-backs, telling the title");
        let fast = remap_wait::remap_fast();
        let hitch_fix = relay_hitch_fix();
        let tell_first = hitch_fix || fast;
        let mut last = 0;
        let mut landed = Vec::new();
        let mut excess_sends: Vec<send::Memory> = Vec::new();
        let mut own_deferreds: Vec<Deferred> = Vec::new();
        let mut lists_to_release: Vec<(Vec<crate::list::Detached>, Vec<usize>, u64)> = Vec::new();
        let mut telling = std::time::Instant::now();
        for item in items {
            telling = match item {
                Late::Run(mut flight) => {
                    crate::frame_trace::mark("land.flight", batch, flight.fence);
                    last = flight.number;
                    #[cfg(feature = "diagnostics")]
                    {
                        let what = "a flight landed (value: its host fence)";
                        crate::timeline::told(what, 0, flight.fence);
                    }
                    if !tell_first
                        || !flight.texture_back_ranges.is_empty()
                        || !flight.deferred_back_ranges.is_empty()
                    {
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                    }
                    if let Some(card) = flight.card {
                        if tell_first {
                            self.card_done_deferred(card, &mut excess_sends);
                        } else {
                            self.card_done(card);
                        }
                    }
                    if let Some(own) = flight.own {
                        if tell_first {
                            own_deferreds.push(own.landed_deferred());
                        } else {
                            own.landed();
                        }
                    }
                    if hitch_fix {
                        if !flight.lists.is_empty() {
                            lists_to_release.push((flight.lists, flight.order, flight.fence));
                        }
                    } else {
                        for detached in &mut flight.lists {
                            detached.release_tables();
                            // (`VICTORY_SCRATCH_AT_LANDING=1`; else nothing.)
                            detached.release_scratch(&self.fence, flight.fence);
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(w) => {
                    w.land();
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        ask_ahead::landed();
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            if !tell_first {
                bury(last);
            }
        }
        if !tell_first {
            crate::frame_trace::mark("land.rest", batch, 0);
            stage.next("landing: the rest");
            self.log_messages();
            crate::land::spent(crate::land::stat::REST, telling);
            RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                hand_written,
                hand_scratch,
                taken,
                landed_items,
                ..
            } = &mut *line;
            *landed_items = *taken;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            if fast {
                if let Some(mut hand) = hand_written.take() {
                    hand.clear();
                    if hand.capacity() <= 4096 {
                        *hand_scratch = Some(hand);
                    }
                }
                written.clear();
                *lists = 0;
                for item in items.iter() {
                    if let Late::Run(flight) = item {
                        *lists += flight.order.len().max(1);
                        written.extend(flight.back.iter().flat_map(|(_, r)| r.iter().map(DeclRange::span)));
                        written.extend(flight.texture_back_ranges.iter().copied());
                    }
                }
                join_ranges_in_place(written);
            } else {
                *hand_written = None;
                // What is still in the air, from the flights that are.
                written.clear();
                *lists = 0;
                let mut ranges = Vec::new();
                for item in items.iter() {
                    if let Late::Run(flight) = item {
                        *lists += flight.order.len().max(1);
                        ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().map(DeclRange::span)));
                        ranges.extend(flight.texture_back_ranges.iter().copied());
                    }
                }
                join_ranges(written, ranges);
            }
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
            line.publish_busy();
        }
        crate::frame_trace::mark("land.done", batch, 0);
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        if tell_first {
            crate::frame_trace::mark("land.rest", batch, 0);
            stage.next("landing: the rest");
            if hitch_fix {
                if last > 0
                    || !excess_sends.is_empty()
                    || !own_deferreds.is_empty()
                    || !lists_to_release.is_empty()
                {
                    enqueue_bury(BuryWork {
                        last,
                        excess_sends,
                        own_deferreds,
                        lists_to_release,
                        #[cfg(test)]
                        on_done: None,
                    });
                }
            } else {
                let retired = if last > 0 { take_ready_retired(last) } else { Vec::new() };
                remap_bury_enqueue(RemapBuryBatch {
                    retired,
                    excess_sends,
                    deferred_owns: own_deferreds,
                });
            }
            self.log_messages();
            crate::land::spent(crate::land::stat::REST, telling);
            RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut FastSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // Write marks' CHECK, from the same results (its state words above them).
        // SAFETY: as above; the mapping is twice the results.
        unsafe { compare_plan::count_back(std::iter::once(plan), work.differs.1 as *const u32, differs.len()) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        plan.check_gpu_ro(differs);
        let cf_fast = compare_fetch_fast();
        if cf_fast {
            let mut rel_buf: Vec<u32> = Vec::new();
            for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
                if !r.compared {
                    for p in 0..r.span.pieces {
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                            pieces.push((i, lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                } else {
                    rel_buf.clear();
                    compare_fetch_fast::scan_flagged_indices(differs, r.at, r.span.pieces, &mut rel_buf);
                    for &p in &rel_buf {
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                            pieces.push((i, lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                }
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        } else {
            for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
                for p in 0..r.span.pieces {
                    if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                        continue;
                    }
                    let (lo, hi) = r.shadow.card_piece(&r.span, p);
                    if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                        pieces.push((i, lo, hi, total));
                        total += (hi - lo) as u64;
                    }
                }
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if fetch_shrink() {
            // Under the submission lock; the last fetch into it was waited
            // for and its merges (`wide_run` too) done before it returned.
            shrink_fetch(self, &mut work.fetched, &mut work.fetched_large_at, total);
        }
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            let mut times = card_times::Stamps::default();
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if cf_fast {
                        let mut k = 0usize;
                        while k < pieces.len() {
                            let (i, lo, mut hi, at) = pieces[k];
                            let shadow = &plan.ranges[i].shadow;
                            let mut end_at = at + (hi - lo) as u64;
                            let mut m = k + 1;
                            while m < pieces.len()
                                && std::sync::Arc::ptr_eq(shadow, &plan.ranges[pieces[m].0].shadow)
                                && pieces[m].1 == hi
                                && pieces[m].3 == end_at
                            {
                                hi = pieces[m].2;
                                end_at = at + (hi - lo) as u64;
                                m += 1;
                            }
                            times.kind(list, card_times::Kind::LandingFetch, 0);
                            list.CopyBufferRegion(fetched, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                            k = m;
                        }
                    } else {
                        for &(i, lo, hi, at) in &pieces {
                            times.kind(list, card_times::Kind::LandingFetch, 0);
                            list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                        }
                    }
                    times.close(list);
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    last_file::sent(last_file::Queue::Direct, last_file::Fence::Host, &self.fence, *submitted, last_file::Held { lists: 1, ..Default::default() });
                    let was_working = working(false);
                    if cf_fast {
                        let _ = compare_fetch_fast::wait_fetch_fence_fast(&self.fence, *submitted, self.event, "fetching shader writes")?;
                    } else {
                        wait_host_fence(&self.fence, *submitted, self.event, "fetching shader writes")?;
                    }
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            // Its run was waited for above.
            card_times::waited(times);
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false, false);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `VICTORY_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], &[], false, false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let apart = sender::should_publish_submission(
            sender::split_send(),
            sender::present_overlap(),
            sender::sends_pending(),
        );
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true, apart)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let after = std::time::Instant::now();
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let pre_ranges = present_overlap_asked().then(|| {
            sent.back
                .iter()
                .flat_map(|(_, ranges)| ranges.iter().map(DeclRange::span))
                .chain(sent.texture_back_ranges.iter().copied())
                .filter(|r| r.0 < r.1)
                .collect::<Vec<_>>()
        });
        let most = {
            let mut line = line();
            if crate::cpu_counts::enabled() { line.target_frame = crate::cpu_counts::wall::latest(); }
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            if let Some(new_ranges) = pre_ranges.as_deref() {
                join_ranges_fast(written, new_ranges);
            } else {
                join_ranges(
                    written,
                    sent.back
                        .iter()
                        .flat_map(|(_, ranges)| ranges.iter().map(DeclRange::span))
                        .chain(sent.texture_back_ranges.iter().copied()),
                );
            }
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                deferred_back_ranges: sent.deferred_back_ranges,
                _hoist_lists: sent.hoist_lists,
            }));
            items.extend(sent.writes.into_iter().map(Late::Write));
            let over = *flying >= late_most();
            line.publish_busy();
            over
        };
        // Published: in the air from here on; the sender sends it.
        if let Some(handoff) = sent.handoff {
            sender::publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
            drop(submitted);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
            drop(submitted);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            if flight_pace() {
                drop(submitted);
                relay_wait(WHY_MOST, |line| line.lists < late_most());
            } else {
                relay_wait(WHY_MOST, |line| line.lists < late_most());
                drop(submitted);
            }
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
            drop(submitted);
        } else {
            LINE_MOVED.notify_one();
            drop(submitted);
        }
        // Published: the helper thread does it, poked by every landing
        // ([`late_helper`]), and this one goes on to the next submission.
        if !apart {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, false) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            if crate::cpu_counts::enabled() { line.target_frame = crate::cpu_counts::wall::latest(); }
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().map(DeclRange::span))
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                deferred_back_ranges: sent.deferred_back_ranges,
                _hoist_lists: sent.hoist_lists,
            }));
            items.extend(sent.writes.into_iter().map(Late::Write));
            line.publish_busy();
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    line.publish_busy();
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                let taken = std::mem::take(&mut line.line);
                line.publish_busy();
                taken
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                {
                    working(false);
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(Some(*submitted));
                    unsafe { wait_or_poll_host_fence(&self.fence, *submitted, self.event, "settling submissions sent ahead") };
                    stood(waiting);
                    working(true);
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen: FastSet<(usize, usize, usize)> = Default::default();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                            // (`VICTORY_SCRATCH_AT_LANDING=1`; else nothing.)
                            detached.release_scratch(&self.fence, flight.fence);
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(w) => w.land(),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            ask_ahead::landed();
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// Records all hoisted pre-write indirect clamps for `group_runs` into a
    /// dedicated pooled command list (`VICTORY_CLAMP_AHEAD=1`). Every list in
    /// `group_runs` is distinct (guaranteed by [`plan_hoist_groups`]).
    fn record_hoist_group(&self, group_runs: &[&HostList]) -> Option<(HoistList, ID3D12CommandList)> {
        let guards: Vec<_> = group_runs.iter().map(|l| l.deferred()).collect();
        let entries: Vec<crate::indirect::HoistGroupList<'_>> = group_runs
            .iter()
            .zip(guards.iter())
            .map(|(l, d)| {
                let card_budget = if d.hoisted_budget_zero {
                    l.card_budget
                        .get()
                        .and_then(|c| c.as_ref())
                        .zip(l.budget.get().and_then(|b| b.as_ref()).map(Budget::place))
                } else {
                    None
                };
                crate::indirect::HoistGroupList {
                    clamps: &d.hoisted_clamps,
                    card_budget,
                    had_inline_clamp: d.had_inline_clamp,
                }
            })
            .collect();
        if entries.iter().all(|e| e.clamps.is_empty()) {
            return None;
        }
        let kept = if prelude_pool() {
            PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop()
        } else {
            None
        };
        let mut hoist_list = HoistList(kept.or_else(|| self.make_prelude().map(|p| (p, now_ms()))));
        let Some(((allocator, list), made)) = hoist_list.0.as_mut() else {
            fail(format_args!("no host list for hoisted indirect clamps"));
        };
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1]);
        let (allocator, list) = (&*allocator, &*list);
        let mut times = card_times::Stamps::default();
        let mut dispatched = 0u64;
        // SAFETY: freshly pooled allocator/list not executing on GPU; all
        // buffers are owned by `group_runs` for the lifetime of this flight.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                times.kind(list, card_times::Kind::OwnClamp, 0);
                dispatched = crate::indirect::record_hoisted_group(list, &entries);
                times.close(list);
                list.Close()
            })
        };
        drop(entries);
        drop(guards);
        if let Err(e) = recorded {
            fail(format_args!("a hoisted indirect clamp list did not record ({e})"));
        }
        card_times::unsent(times);
        crate::indirect::note_clamp_ahead_group(dispatched);
        let cmd: ID3D12CommandList = list.cast().ok()?;
        Some((hoist_list, cmd))
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    ///
    /// `publish` ([`sender::split_send`], with `late`): the submission is
    /// prepared and published, and the thread that sends submissions sends
    /// it (`Sent::handoff`); else it is sent here, after every one published.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        publish: bool,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut wall_stage = crate::cpu_counts::wall::span("setup");
        let mut stage = crate::timeline::span("submit: the submission lock");
        let trace_stage = |name| {
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark(name, 0, 0);
            }
        };
        trace_stage("submit.lock");
        let mut submitted = { let _wall = crate::cpu_counts::wall::span("submit lock"); self.submitted.lock().unwrap_or_else(|e| e.into_inner()) };
        let locked = ask_ahead::locked();
        // What goes to the queue from here goes behind what was published
        // (with `VICTORY_SUBMIT_SPLIT` unset nothing ever is, and this
        // returns at once).
        if !publish {
            sender::wait_sent();
        }
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            let id = run.take_upscale();
            if crate::streamline::fsr::ml_active() {
                let camera = std::mem::take(&mut run.deferred().framegen_camera);
                crate::streamline::submitted(id, Some(camera));
            } else if id != 0 {
                crate::streamline::submitted(id, None);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late { crate::heap_marks::needed() } else { 0 };
        // Else with [`heap_sync_first`]: the heaps' records begun now, beside
        // the planning of steps done on the card and the look at flights.
        let first_heaps = (late && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut batch = Batch::reused();
        let watch_ask_fast = crate::watch::watch_ask_fast();
        let watch_fast = crate::watch::watch_fast();
        let steps_fast = submit_steps_fast();
        let spans_carry = watch_fast || steps_fast || submit_v2_watch();
        // `VICTORY_ASK_FIRST`: the submission's one asking begun now, on a
        // thread of its own, beside the planning and the look at flights
        // below; it is waited for where it was made before.
        // `VICTORY_ASK_AHEAD`: or the asking made ahead for it is picked up.
        let mut picked = ask_ahead::take(locked, late, runs, parts);
        let mut carry_ready: Vec<(u64, usize)> = Vec::new();
        let mut carry_ready_fast: Vec<crate::queue::ReadyRun> = Vec::new();
        let mut carry_landings: u64 = 0;
        let mut carry_alloc_epoch: u64 = 0;
        let mut spans_loaded_for_title = false;
        if watch_ask_fast {
            if let Some(p) = picked.as_mut() {
                carry_ready_fast = std::mem::take(&mut p.carry_ready_fast);
                carry_landings = p.carry_landings;
                carry_alloc_epoch = p.carry_alloc_epoch;
                if let Some((saved_spans, saved_at)) = p.saved_spans.take() {
                    let old_spans = std::mem::replace(&mut batch.spans, saved_spans);
                    let old_at = std::mem::replace(&mut batch.spans_at, saved_at);
                    ask_ahead::recycle_spans(old_spans, old_at);
                    spans_loaded_for_title = true;
                }
            }
        } else if spans_carry
            && let Some(p) = picked.as_mut()
        {
            if watch_fast {
                carry_ready = std::mem::take(&mut p.carry_ready);
                carry_landings = p.carry_landings;
            }
            if let Some((saved_spans, saved_at)) = p.saved_spans.take() {
                batch.spans = saved_spans;
                batch.spans_at = saved_at;
                spans_loaded_for_title = true;
            }
        }
        let asked_first = (picked.is_none() && late && crate::watch::first() && !upcheck::on()).then(|| {
            let ranges = if watch_ask_fast {
                { let _walk = crate::cpu_counts::wall::span("walk: refresh spans, first"); batch.copy_spans_fast(runs); }
                let mut ranges = crate::watch::take_ranges_buf();
                batch.fill_ranges_into(&mut ranges);
                SPLIT[8].fetch_add(ahead.so_far(), Ordering::Relaxed);
                carry_ready_fast = crate::queue::ready_runs_prefix_fast();
                carry_landings = ask_ahead::landings_now();
                carry_alloc_epoch = crate::watch::alloc_epoch();
                spans_loaded_for_title = true;
                ranges
            } else {
                {
                    let _walk = crate::cpu_counts::wall::span("walk: refresh spans, first");
                    if submit_v2_watch() {
                        batch.copy_spans_v2(runs);
                    } else {
                        batch.copy_spans(runs);
                    }
                }
                let ranges: Vec<(usize, usize)> = batch.spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)).collect();
                SPLIT[8].fetch_add(ahead.so_far(), Ordering::Relaxed);
                if watch_fast {
                    carry_ready = crate::queue::ready_runs_prefix();
                    carry_landings = ask_ahead::landings_now();
                }
                if spans_carry {
                    spans_loaded_for_title = true;
                }
                ranges
            };
            let first = crate::watch::ask_first(ranges);
            ahead.part(0);
            first
        });
        // Whether flights were settled for the sweep meanwhile.
        let mut settled_for_sweep = false;
        wall_stage.next("steps given to the card");
        trace_stage("submit.card_steps");
        stage.next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let own = if late { self.card_steps(runs) } else { None };
        ahead.part(12);
        wall_stage.next("waiting for flights it reads from");
        trace_stage("submit.flights");
        stage.next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        // Steps the card took, and copies at their place that need flights' bytes all the same:
        // wait only until those flights have landed (`VICTORY_PLACED_WAIT`).
        if let Some(taken) = &own
            && !taken.placed_wait().is_empty()
        {
            card_steps::wait_for_placed(taken.placed_wait());
            waited_for_flights = true;
        }
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. (Begun first:
        // again after a wait for flights, whose landings wrote title memory,
        // as the round began here saw them; the first is not waited for.)
        // With a mark (`crate::heap_marks`): that round, unless the
        // submission waited for flights, whose landings came after it.
        let heaps_synced = match first_heaps {
            Some(first) if !waited_for_flights => {
                HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                first
            }
            first => {
                if let Some(first) = first {
                    HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                    std::mem::forget(first);
                }
                if heaps_mark != 0 && !waited_for_flights {
                    crate::descriptor::begin_sync_heaps_after(heaps_mark)
                } else {
                    crate::descriptor::begin_sync_heaps()
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let title_parts = parts;
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        // The plan for two queues: the textures' states before the preludes
        // move them.
        let probe = two_queues::on().then(|| two_queues::probe(runs));
        wall_stage.next("the sweep");
        trace_stage("submit.sweep");
        stage.next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if sweep_off_thread() {
            // With the whole sweep on its thread (`sweeper`), the submitting
            // thread only checks the gate and gives the word, whatever is in
            // the air, and never settles for the sweep.
            let asked = std::time::Instant::now();
            sweep();
            sweeper::submit_side(asked.elapsed());
        } else if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + self.sweep_every_ms() {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            settled_for_sweep = true;
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        wall_stage.next("gathering what to ask about");
        trace_stage("submit.gather");
        stage.next("submit: gathering what to ask about");
        // The helpers awake from here to the end (`VICTORY_PASSES_HOT`,
        // `crate::shadow::passes_hot_us`): this submission's passes find
        // them so, the waking overlapping the asking below.
        let _hot = crate::shadow::hot();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            if watch_ask_fast {
                let again = waited_for_flights || settled_for_sweep;
                if spans_loaded_for_title {
                    let title_runs = &runs[usize::from(own.is_some())..];
                    batch.own_ranges.clear();
                    batch.joined_carried_ranges.clear();
                    batch.joined_forced_ranges.clear();
                    {
                        let _walk = crate::cpu_counts::wall::span("walk: refresh spans, again");
                        if let Some(own) = &own {
                            batch.extend_own_spans_fast(&[own.list()]);
                        }
                        if let Some(p) = &picked
                            && title_runs.len() > p.lists
                        {
                            let gp = crate::queue::going_parts();
                            let going_num = crate::queue::going();
                            let epoch_ok = !again && crate::watch::alloc_epoch() == carry_alloc_epoch;
                            if title_parts.first() == Some(&p.lists) && gp.len() == title_parts.len() {
                                let mut carried_parts = 0u64;
                                for (idx, &start_idx) in title_parts.iter().enumerate() {
                                    let end_idx = title_parts.get(idx + 1).copied().unwrap_or(title_runs.len());
                                    let (part_num, part_len, passed_wait) = gp[idx];
                                    let matched = if epoch_ok
                                        && !passed_wait
                                        && part_num != going_num
                                        && part_len == end_idx.saturating_sub(start_idx)
                                    {
                                        carry_ready_fast
                                            .iter()
                                            .position(|r| r.number == part_num && r.lists.is_none_or(|n| n == part_len))
                                    } else {
                                        None
                                    };
                                    if let Some(pos) = matched {
                                        let entry = carry_ready_fast.remove(pos);
                                        if !entry.wait_free {
                                            carry_ready_fast.clear();
                                        }
                                        carried_parts += 1;
                                        batch.extend_joined_carried_fast(&title_runs[start_idx..end_idx]);
                                    } else {
                                        carry_ready_fast.clear();
                                        batch.extend_joined_forced_fast(&title_runs[start_idx..end_idx]);
                                    }
                                }
                                if carried_parts != 0 {
                                    crate::watch::count_ask_fast(crate::watch::STAT_JOINED_CARRIED, carried_parts);
                                }
                            } else {
                                carry_ready_fast.clear();
                                batch.extend_joined_forced_fast(&title_runs[p.lists..]);
                            }
                        }
                    }
                    batch.ranges.clear();
                    SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                    wall_stage.next("asking the write watch");
                    trace_stage("submit.watch");
                    stage.next("submit: asking the write watch");
                    if again {
                        carry_ready_fast.clear();
                    }
                    match asked_first {
                        Some(first) => {
                            first.wait();
                            ASKED_FIRST[0].fetch_add(1, Ordering::Relaxed);
                            if again {
                                ASKED_FIRST[1].fetch_add(1, Ordering::Relaxed);
                                batch.fill_ranges();
                                crate::watch::ask_once(&batch.ranges);
                            } else if !crate::watch::asking_kept() {
                                batch.fill_ranges();
                                if crate::watch::ask_more(&batch.ranges) {
                                    ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                                }
                            } else if !batch.own_ranges.is_empty() && crate::watch::ask_more(&batch.own_ranges) {
                                ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        None => match picked {
                            Some(p) => {
                                let own_r = std::mem::take(&mut batch.own_ranges);
                                let carried_r = std::mem::take(&mut batch.joined_carried_ranges);
                                let forced_r = std::mem::take(&mut batch.joined_forced_ranges);
                                let ok = ask_ahead::pick_up_ask_fast(p, again, &forced_r, &carried_r, &own_r, || {
                                    batch.fill_ranges();
                                    batch.ranges.clone()
                                });
                                batch.own_ranges = own_r;
                                batch.joined_carried_ranges = carried_r;
                                batch.joined_forced_ranges = forced_r;
                                if !ok {
                                    carry_ready_fast.clear();
                                }
                            }
                            None => {
                                batch.fill_ranges();
                                crate::watch::ask_once(&batch.ranges);
                            }
                        },
                    }
                } else {
                    { let _walk = crate::cpu_counts::wall::span("walk: refresh spans, again"); batch.copy_spans_fast(runs); }
                    batch.fill_ranges();
                    SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                    wall_stage.next("asking the write watch");
                    trace_stage("submit.watch");
                    stage.next("submit: asking the write watch");
                    carry_ready_fast.clear();
                    crate::watch::ask_once(&batch.ranges);
                }
            } else if spans_carry && spans_loaded_for_title {
                let title_runs = &runs[usize::from(own.is_some())..];
                let mut own_ranges = Vec::new();
                let mut joined_ranges = Vec::new();
                {
                    let _walk = crate::cpu_counts::wall::span("walk: refresh spans, again");
                    if let Some(own) = &own {
                        own_ranges = batch.extend_copy_spans(&[own.list()], false);
                    }
                    if let Some(p) = &picked
                        && title_runs.len() > p.lists
                    {
                        joined_ranges = batch.extend_copy_spans(&title_runs[p.lists..], true);
                    }
                }
                batch.ranges.clear();
                SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                wall_stage.next("asking the write watch");
                trace_stage("submit.watch");
                stage.next("submit: asking the write watch");
                let again = waited_for_flights || settled_for_sweep;
                if again {
                    carry_ready.clear();
                }
                match asked_first {
                    Some(first) => {
                        first.wait();
                        ASKED_FIRST[0].fetch_add(1, Ordering::Relaxed);
                        if again {
                            ASKED_FIRST[1].fetch_add(1, Ordering::Relaxed);
                            batch.fill_ranges();
                            crate::watch::ask_once(&batch.ranges);
                        } else if !crate::watch::asking_kept() {
                            batch.fill_ranges();
                            if crate::watch::ask_more(&batch.ranges) {
                                ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                            }
                        } else if !own_ranges.is_empty() && crate::watch::ask_more(&own_ranges) {
                            ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    None => match picked {
                        Some(p) => {
                            let ok = ask_ahead::pick_up_fast(p, again, &joined_ranges, &own_ranges, || {
                                batch.fill_ranges();
                                batch.ranges.clone()
                            });
                            if !ok {
                                carry_ready.clear();
                            }
                        }
                        None => {
                            batch.fill_ranges();
                            crate::watch::ask_once(&batch.ranges);
                        }
                    },
                }
            } else {
                { let _walk = crate::cpu_counts::wall::span("walk: refresh spans, again"); batch.copy_spans(runs); }
                batch.fill_ranges();
                SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                wall_stage.next("asking the write watch");
                trace_stage("submit.watch");
                stage.next("submit: asking the write watch");
                match asked_first {
                    // Begun beside the first steps: waited for here. Made again,
                    // whole, if flights were waited for or settled since (what
                    // they landed is title memory written); else only what it
                    // does not hold is asked: the ranges of the list of steps
                    // done on the card, which was made after it.
                    Some(first) => {
                        first.wait();
                        ASKED_FIRST[0].fetch_add(1, Ordering::Relaxed);
                        if waited_for_flights || settled_for_sweep {
                            ASKED_FIRST[1].fetch_add(1, Ordering::Relaxed);
                            crate::watch::ask_once(&batch.ranges);
                        } else if crate::watch::ask_more(&batch.ranges) {
                            ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    None => match picked {
                        // (The title's lists: not the steps list put first.)
                        Some(p) => ask_ahead::pick_up(p, waited_for_flights || settled_for_sweep, &runs[usize::from(own.is_some())..], &batch.ranges),
                        None => crate::watch::ask_once(&batch.ranges),
                    },
                }
            }
            split.part(0);
            wall_stage.next("title bytes under flights' writes");
            trace_stage("submit.title_bytes");
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { batch.stale_under_flights() } else { Vec::new() };
            if !stale.is_empty() {
                carry_ready.clear();
                carry_ready_fast.clear();
                if (spans_carry || watch_ask_fast) && batch.ranges.is_empty() {
                    batch.fill_ranges();
                }
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &batch.ranges);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        wall_stage.next("refreshes ahead of writes");
        trace_stage("submit.ahead");
        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        wall_stage.next("the lists' steps");
        trace_stage("submit.lists");
        stage.next("submit: the lists' steps");
        // With thin lists and `VICTORY_THIN_UPLOAD_ORDER=1`: the uploads that
        // texture passes recorded, once the passes this submission's lists may
        // have read slots of have ended, go on the prelude of its first title
        // list, ahead of that list's own (`crate::texture::hoist`).
        let first_title_run = usize::from(own.is_some());
        let mut hoisted = if crate::texture::hoist::on() && runs.len() > first_title_run {
            let before = crate::texture::hoist::submission_before(
                runs[first_title_run..].iter().map(|r| r.deferred().upload_mark),
            );
            crate::texture::hoist::take(before)
        } else {
            Vec::new()
        };
        let hoist_groups = if crate::indirect::clamp_ahead_on() {
            let infos: Vec<HoistListInfo> = runs
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let d = l.deferred();
                    HoistListInfo {
                        ptr: std::ptr::from_ref(*l) as usize,
                        has_hoisted: !d.hoisted_clamps.is_empty(),
                        writes_buffer: l.ever_wrote_buffer(),
                        has_detiles: !d.detiles.is_empty()
                            || l.has_prelude_uploads.load(Ordering::Relaxed)
                            || (idx == first_title_run && !hoisted.is_empty()),
                    }
                })
                .collect();
            plan_hoist_groups(&infos, &parts)
        } else {
            Vec::new()
        };
        let mut hoist_lists: Vec<HoistList> = Vec::new();
        let mut next_group = 0usize;
        for (run_idx, list) in runs.iter().enumerate() {
            let mut claimed = Vec::new();
            if run_idx == first_title_run && !hoisted.is_empty() {
                claimed = list.claim_hoisted(&mut batch, std::mem::take(&mut hoisted));
            }
            list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            firsts.push(lists.len());
            if next_group < hoist_groups.len() && hoist_groups[next_group].start == run_idx {
                let range = hoist_groups[next_group].clone();
                next_group += 1;
                if let Some((hoist_list, cmd)) = self.record_hoist_group(&runs[range]) {
                    lists.push(Some(cmd));
                    hoist_lists.push(hoist_list);
                }
            }
            // (None unless `VICTORY_PRELUDE_UPLOADS=1` or `VICTORY_THIN_UPLOAD_ORDER=1`.)
            let mut uploads = list.prelude_uploads(&mut batch);
            if !claimed.is_empty() {
                claimed.append(&mut uploads);
                uploads = claimed;
            }
            if let Some(prelude) = list.prelude(&uploads, this_submission) {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
        }
        batch.fill();
        wall_stage.next("the last refreshes");
        trace_stage("submit.refresh");
        stage.next("submit: the last refreshes");
        batch.flush();
        if watch_ask_fast {
            ask_ahead::end_and_post_ask_fast(locked, late, &carry_ready_fast, carry_landings, carry_alloc_epoch);
        } else if watch_fast {
            ask_ahead::end_and_post_fast(locked, late, &carry_ready, carry_landings);
        } else if steps_fast {
            crate::watch::ask_once_end();
            ask_ahead::post_steps_fast(locked, late, runs);
        } else {
            crate::watch::ask_once_end();
            ask_ahead::post(locked, late);
        }
        split.part(2);
        wall_stage.next("snapshots");
        trace_stage("submit.snapshots");
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        split.part(3);
        wall_stage.next("copies in the card's memory");
        trace_stage("submit.card_copies");
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        // (Published: the thread that sends it waits, for the flights ahead
        // of it.)
        if flown && !publish && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            let elapsed = settling.elapsed();
            compare_waited(elapsed);
            settled += elapsed;
        }
        // Published: not while as many as may be are waiting to be sent,
        // each with bytes of its own ([`sender::wait_room`]). (Not
        // preparing: the wait has its place on the sender's line, and on the
        // split line it is with the wait for the lock.)
        if publish {
            trace_stage("submit.room");
            let waited = sender::wait_room();
            if !waited.is_zero() {
                settled += waited;
                split.part(11);
            }
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        trace_stage("submit.declare");
        let picked = { let _walk = crate::cpu_counts::wall::span("walk: picked"); crate::picked::declare(runs) };
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        // With `VICTORY_NO_MIRROR=1`, revive any mirrorless target of a placed
        // copy BEFORE `card_take` so its baseline goes up in this submission
        // rather than queueing `(0, len)` in `card.dirty` after `card_take`
        // (which would skip this flight's shader writes in `land_card`).
        if crate::shadow::no_mirror() {
            for (shadow, _, _) in &batch.placed {
                shadow.note_shader_write();
            }
        }
        let declared = { let _walk = crate::cpu_counts::wall::span("walk: declared writes"); declared_writes(runs) };
        // Published: what goes up is taken here, before the next
        // submission's steps and refreshes write the CPU sides ([`send`]);
        // the list that sends it is recorded by the thread that sends.
        let mut publish = publish;
        let (card, take) = if publish {
            trace_stage("submit.take");
            let take = {
                let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                trace_stage("submit.take_locked");
                self.card_take(&declared, &picked, Some(&mut *order))
            };
            match sender::kept_with(take.as_ref()) {
                None => (None, take),
                // Only what is its own is published: this one is recorded
                // and sent here, behind every published one.
                Some(why) => {
                    publish = false;
                    let waiting = std::time::Instant::now();
                    trace_stage("submit.kept");
                    let card = self.record_kept(take, why, &mut submitted, flown);
                    settled += waiting.elapsed();
                    (card, None)
                }
            }
        } else {
            (self.card_before(&declared, &picked, flown), None)
        };
        trace_stage("submit.placed");
        if let Some(probe) = probe {
            let finished = FINISHED.load(Ordering::Acquire);
            let carded = card.is_some() || take.is_some();
            two_queues::place(probe, this_submission, carded, own.is_some(), runs.len(), finished);
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        split.part(4);
        if publish {
            // Its fence value now, under the lock: what is sent later, by
            // any thread, signals a higher one.
            *submitted += 1;
            trace_stage("submit.handoff");
            let back = crate::picked::with(declared, &picked.written);
            let (mut texture_back_ranges, mut deferred_back_ranges, mut writes) = (Vec::new(), Vec::new(), Vec::new());
            if steps_fast || crate::shadow::wide_fast() {
                for list in runs {
                    let deferred = list.deferred();
                    if !deferred.texture_backs.is_empty() {
                        texture_back_ranges.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
                    }
                    if !deferred.backs.is_empty() {
                        deferred_back_ranges.extend(deferred.backs.iter().map(back_span));
                    }
                    if !deferred.writes.is_empty() {
                        writes.extend(deferred.writes.iter().cloned());
                    }
                }
            } else {
                for list in runs {
                    let deferred = list.deferred();
                    texture_back_ranges.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
                    deferred_back_ranges.extend(deferred.backs.iter().map(back_span));
                }
                writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            }
            SUBMISSION_US[0].fetch_add(started.elapsed().saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            if crate::frame_trace::detailed() {
                let draws = runs.iter().map(|l| l.trace_draws.load(Ordering::Relaxed)).sum();
                crate::frame_trace::mark("send.draws", *submitted, draws);
                crate::frame_trace::mark("send.kind", *submitted, two_queues::title_kind().map_or(u64::MAX, u64::from));
            }
            let handoff = sender::Handoff {
                number: this_submission,
                fence: *submitted,
                lists,
                firsts,
                parts,
                take,
                flown,
                heaps: heaps_synced,
                #[cfg(feature = "diagnostics")]
                compute: two_queues::title_kind() == Some(two_queues::COMPUTE),
            };
            let sent = Sent {
                number: this_submission,
                card: None,
                back,
                own,
                texture_back_ranges,
                deferred_back_ranges,
                writes,
                hoist_lists,
                handoff: Some(Box::new(handoff)),
            };
            batch.give_back();
            working(was_working);
            trace_stage("submit.post");
            return Some((submitted, sent));
        }
        wall_stage.next("waiting for the heaps' records");
        trace_stage("submit.heaps");
        stage.next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        wall_stage.next("sending");
        trace_stage("submit.send");
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists(*submitted) {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            compare_plan::check_list_last(&lists, card.as_ref().and_then(|c| c.check.as_ref()));
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                let mut from = 0;
                for to in cuts.into_iter().chain([lists.len()]) {
                    self.queue.ExecuteCommandLists(&lists[from..to]);
                    from = to;
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            if signalled.is_ok() { last_file::sent(last_file::Queue::Direct, last_file::Fence::Host, &self.fence, *submitted, last_file::held(lists.len(), runs.len(), card.as_ref())); }
            awake::sent(&self.device);
            #[cfg(feature = "diagnostics")]
            crate::timeline::sent(sending, *submitted, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
            self.card_sent();
            if card_times::on() {
                self.card_times_sent(runs, *submitted);
            }
            wall_stage.next("noting what is in the air");
            trace_stage("submit.publish");
            stage.next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let (mut texture_back_ranges, mut deferred_back_ranges, mut writes) = (Vec::new(), Vec::new(), Vec::new());
            if steps_fast || crate::shadow::wide_fast() {
                for list in runs {
                    let deferred = list.deferred();
                    if !deferred.texture_backs.is_empty() {
                        texture_back_ranges.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
                    }
                    if !deferred.backs.is_empty() {
                        deferred_back_ranges.extend(deferred.backs.iter().map(back_span));
                    }
                    if !deferred.writes.is_empty() {
                        writes.extend(deferred.writes.iter().cloned());
                    }
                }
            } else {
                for list in runs {
                    let deferred = list.deferred();
                    texture_back_ranges.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
                    deferred_back_ranges.extend(deferred.backs.iter().map(back_span));
                }
                writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                deferred_back_ranges,
                writes,
                hoist_lists,
                handoff: None,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        compare_plan::check_list_last(&lists, card.as_ref().and_then(|c| c.check.as_ref()));
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                if let Err(e) = self.queue.Signal(&self.fence, *submitted) {
                    fail(format_args!("synchronous submission: signaling host fence {} failed: {e}", *submitted));
                }
                last_file::sent(last_file::Queue::Direct, last_file::Fence::Host, &self.fence, *submitted, last_file::held(group.len(), runs.len(), card.as_ref()));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
                working(false);
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(*submitted));
                wait_or_poll_host_fence(&self.fence, *submitted, self.event, "synchronous submission");
                stood(started);
                working(true);
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        // (Every group was waited for: the last signal covers them all.)
        if card_times::on() {
            self.card_times_sent(runs, *submitted);
        }
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        wall_stage.next("copying back");
        trace_stage("submit.copy_back");
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut FastSet::default());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for write in &list.deferred().writes {
                write.land();
            }
        }
        ask_ahead::landed();
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // DRED can classify a removal even without a reported fault address.
            match dred.cast::<ID3D12DeviceRemovedExtendedData2>() {
                Ok(dred2) => {
                    let state = dred2.GetDeviceState();
                    let name = match state {
                        D3D12_DRED_DEVICE_STATE_HUNG => "hung",
                        D3D12_DRED_DEVICE_STATE_FAULT => "fault",
                        D3D12_DRED_DEVICE_STATE_PAGEFAULT => "page fault",
                        D3D12_DRED_DEVICE_STATE_UNKNOWN => "unknown",
                        _ => "unrecognized",
                    };
                    text.push_str(&format!("; DRED device state {name} ({})", state.0));
                }
                Err(e) => text.push_str(&format!("; DRED device state unavailable ({:#010X})", e.code().0)),
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        if let (Some(r), Some(d)) = (resource, desc) {
            // SAFETY: a live resource.
            let own = unsafe { r.GetDesc() }.Format.0 as u32;
            crate::resource::note_cast("render target", own, d.Format.0 as u32);
        }
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

impl HostList {
    pub(crate) fn trace_draw(&self) {
        if crate::frame_trace::detailed() {
            self.trace_draws.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.take_coming();
        // (Its reads of slots by index are all recorded by now.)
        if crate::texture::hoist::on() {
            self.deferred().upload_mark = Some(crate::texture::hoist::opened());
        }
        if crate::watch::watch_ask_fast() {
            self.build_refresh_spans();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // (After all the close records: their time is the last kind's.)
        if card_times::on() {
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).close(&self.list);
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
        deferred.step_flags_len = deferred.copies.len();
    }

    /// Collapses this list's `Step::Refresh` entries into one `(shadow, min_from, max_to)`
    /// per distinct `Shadow` (`VICTORY_WATCH_ASK_FAST=1`). Called once at [`HostList::close`]
    /// on the parallel recording workers so `victory-submit` skips scanning non-refresh
    /// steps (`Fill`, `GpuWrite`, `Texture`, `Copy`) and duplicate per-shadow refreshes.
    fn build_refresh_spans(&self) {
        let deferred = self.deferred();
        let mut rs = self.refresh_spans.lock().unwrap_or_else(|e| e.into_inner());
        collapse_refresh_spans(&deferred.copies, &mut rs.spans);
        rs.ready = true;
    }

    /// A new host list for one of the title's lists (`crate::list::detach`),
    /// open and empty as it was made or reset: left so, for the title's next
    /// call on its list, a reset, which then has nothing to undo
    /// ([`fresh_open`]); or closed now, as before.
    ///
    /// Each of the title's lists got a new host list at every submission,
    /// closed at once on the submitting thread (an empty list's close, some
    /// 5 us in the driver, 200 a frame) and reset again by the title's reset
    /// (allocator and list) after the reset that made it ready for reuse.
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        // (The marks first: a reset that sees the list left open sees them.)
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// A host list taken from one of the title's lists to run
    /// (`crate::list::detach`): closed first if it was left open
    /// ([`HostList::leave_open`]), as it is when the title submits its list
    /// again without a reset.
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the list is as [`HostList::leave_open`] left it: nothing was
    /// recorded into it since, as far as its title calls and its epoch say.
    /// It is no longer marked so; one left open that something was recorded
    /// into is closed here, for the reset that follows.
    fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if calls == self.title_calls() + 1 && epoch == self.epoch() + 1 {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        if crate::frame_trace::detailed() {
            self.trace_draws.store(0, Ordering::Relaxed);
        }
        self.quiet_waits.restart();
        // Its stamps are read once its last submission completed.
        if card_times::on() {
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).done();
        }
        // Before the epoch moves on below.
        let left_open = self.still_left_open();
        self.changed_something();
        self.recording_epoch.store(next_epoch(), Ordering::Relaxed);
        self.state_epoch.store(next_epoch(), Ordering::Relaxed);
        self.holding.store(false, Ordering::Relaxed);
        self.has_placed.store(false, Ordering::Relaxed);
        self.buffer_written.store(false, Ordering::Relaxed);
        self.budget_zeroed_fast.store(false, Ordering::Relaxed);
        self.indirect_readable_fast.store(0, Ordering::Relaxed);
        *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        crate::streamline::discard_pending(self.upscale.swap(0, Ordering::Relaxed));
        self.hudless.store(0, Ordering::Relaxed);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let transient_staging = if crate::shadow::list_fast_v2() {
            self.deferred().clear_keep_capacity()
        } else {
            let mut old_deferred = std::mem::take(&mut *self.deferred());
            let drained = std::mem::take(&mut old_deferred.transient_staging);
            drop(old_deferred);
            drained
        };
        if !transient_staging.is_empty() {
            let mut standalone = Vec::new();
            for buf in transient_staging {
                if buf.is_standalone() {
                    standalone.push(buf);
                }
            }
            if !standalone.is_empty() {
                retire(standalone);
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.has_writing_twins.store(false, Ordering::Release);
        if crate::shadow::list_fast_v2() {
            self.alias_writes.lock().unwrap_or_else(|e| e.into_inner()).clear_keep_capacity();
        } else {
            *self.alias_writes.lock().unwrap_or_else(|e| e.into_inner()) = AliasWrites::default();
        }
        self.has_prelude_uploads.store(false, Ordering::Relaxed);
        if crate::watch::watch_ask_fast() {
            let mut rs = self.refresh_spans.lock().unwrap_or_else(|e| e.into_inner());
            rs.ready = false;
            rs.spans.clear();
            if rs.spans.capacity() > 512 {
                rs.spans.shrink_to(128);
            }
        }
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        // All submissions have finished, and close returned used buffers to COMMON.
        if indirect_pool() {
            let (given, _) = std::mem::take(&mut *self.batch_args.lock().unwrap_or_else(|e| e.into_inner()));
            if !given.is_empty() {
                let excess = keep_batch_spares(&mut BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner()), given);
                if !excess.is_empty() {
                    retire(excess);
                }
            }
        }
        // Nor runs its prelude: the next submission to need one takes it.
        self.give_prelude();
        // Open and empty since it was made or last reset: the allocator holds
        // nothing, the list nothing recorded (`HostList::leave_open`).
        if left_open {
            FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
        } else {
            // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew
            // here, where it holds nothing that runs; memory stack by
            // skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0.)
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let (allocator, made) = &mut *allocator;
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0]);
            // SAFETY: the list is not executing; a fresh allocator is new
            // and empty.
            let reset = unsafe {
                (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| self.list.Reset(&*allocator, None))
            };
            if let Err(e) = reset {
                fail(format_args!("a host command list did not reset ({e})"));
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// The command about to be recorded is of `kind`, moving `bytes`
    /// (`VICTORY_CARD_TIMES=1`, [`card_times`]): a stamp goes in first if
    /// the list's work so far was of another kind. Off: one test.
    #[inline]
    pub(crate) fn card_kind(&self, kind: card_times::Kind, bytes: u64) {
        if card_times::on() {
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).kind(&self.list, kind, bytes);
        }
    }

    /// As [`HostList::card_kind`], for a copy whose bytes take some
    /// finding: `bytes` is called only with the switch on.
    #[inline]
    pub(crate) fn card_copy(&self, kind: card_times::Kind, bytes: impl FnOnce() -> u64) {
        if card_times::on() {
            let bytes = bytes();
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).kind(&self.list, kind, bytes);
        }
    }

    /// One of our own host lists, just reset: everything recorded into it
    /// until its next reset is of `kind` (`VICTORY_CARD_TIMES=1`), from a
    /// stamp now.
    pub(crate) fn card_whole(&self, kind: card_times::Kind) {
        if card_times::on() {
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).whole(&self.list, kind, true);
        }
    }

    /// The bake's upload list ([`card_times::Kind::BakeList`]): as
    /// [`HostList::card_whole`], the first stamp at its first named
    /// command (it is often left with nothing to run).
    pub(crate) fn card_bake(&self) {
        if card_times::on() {
            self.card_times.lock().unwrap_or_else(|e| e.into_inner()).whole(&self.list, card_times::Kind::BakeList, false);
        }
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// The recording number of this host list (changes only on creation and
    /// [`HostList::reset`]).
    pub(crate) fn recording_epoch(&self) -> u64 {
        self.recording_epoch.load(Ordering::Relaxed)
    }

    /// Texture-state epoch on this host list (advances only when
    /// [`HostList::transition`] inserts or changes a texture's state, or on
    /// [`HostList::reset`]).
    #[inline]
    pub(crate) fn state_epoch(&self) -> u64 {
        self.state_epoch.load(Ordering::Relaxed)
    }

    /// Current tracked state of `resource` in this list, if recorded (used by
    /// `VICTORY_FLICKER_DIAG` to verify whether `draw::State`'s cache drifted).
    pub(crate) fn tracked_state(&self, resource: crate::object::This) -> Option<u32> {
        let copy = crate::resource::host_copy(resource)?;
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states.get(&key).map(|&(_, current, _)| current)
    }

    /// A title call that may record into the list (all but indirect
    /// executions and calls that only change what the next draw or dispatch
    /// binds, `crate::list`): the indirect execution held back, if one is,
    /// is recorded first ([`crate::indirect::merge`]).
    pub(crate) fn title_call(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.flush_indirect();
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            self.quiet_waits.work();
            self.card_kind(card_times::Kind::ExecuteIndirect, 0);
            held.record(&self.list, run);
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether this closed host-owned present-copy list has zero deferred
    /// title/shadow steps, preludes, readbacks, writes, or Streamline notes,
    /// so `VICTORY_PRESENT_OVERLAP=1` can publish it directly onto `SENDS`
    /// inside `Published::Show` without running `Host::submit` or `wait_sent`.
    fn is_plain_present_copy(&self) -> bool {
        if card_times::on()
            || self.upscale.load(Ordering::Relaxed) != 0
            || self.hudless.load(Ordering::Relaxed) != 0
        {
            return false;
        }
        let d = self.deferred();
        if !d.copies.is_empty()
            || !d.prelude_uploads.is_empty()
            || !d.detiles.is_empty()
            || !d.writes.is_empty()
            || !d.backs.is_empty()
            || !d.texture_backs.is_empty()
        {
            return false;
        }
        drop(d);
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        const RT_OR_DSV_STATES: u32 = 0x4 | 0x10 | 0x20;
        let before = match states.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.changed_something();
                // Any already-synced RT/DSV in `draw::State` is already
                // `Occupied` in `self.states`, so a first-seen SRV/UAV bind
                // cannot invalidate cached RT/DSV state.
                return None;
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                    // Only bump `state_epoch` when an already-tracked texture
                    // leaves RENDER_TARGET (0x4), DEPTH_WRITE (0x10), or
                    // DEPTH_READ (0x20) (`0x34`).
                    if (before & RT_OR_DSV_STATES) != 0 {
                        self.state_epoch.fetch_add(1, Ordering::Relaxed);
                    }
                }
                before
            }
        };
        drop(states);
        if before == wanted {
            return None;
        }
        self.alias_count_write(key, wanted);
        Some((texture, before))
    }

    /// Counts a move of host copy `key` into `state` in this list, if that
    /// is a write state, for `crate::texture::alias`
    /// (`VICTORY_ALIAS_REFRESH_CHECKED`; nothing while it is off).
    fn alias_count_write(&self, key: usize, state: u32) {
        if crate::texture::alias_refresh_checked() && crate::texture::writes_in(state) {
            let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
            *writes.written.entry(key).or_default() += 1;
        }
    }

    /// For `crate::texture::alias` (`VICTORY_ALIAS_REFRESH_CHECKED`): the
    /// count (host copy, writes in this list) alias view `placed` was last
    /// brought up to date at, if any, and the count of `source` now, which
    /// becomes the view's (the caller copies when they differ).
    pub(crate) fn alias_seen(
        &self,
        placed: usize,
        source: crate::object::This,
    ) -> (Option<(usize, u64)>, (usize, u64)) {
        let key = crate::resource::host_copy(source).map_or(0, |copy| std::sync::Arc::as_ptr(&copy) as usize);
        let mut writes = self.alias_writes.lock().unwrap_or_else(|e| e.into_inner());
        let now = (key, writes.written.get(&key).copied().unwrap_or(0));
        (writes.seen.insert(placed, now), now)
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            if (before & (0x4 | 0x10 | 0x20)) != 0 {
                self.state_epoch.fetch_add(1, Ordering::Relaxed);
            }
            self.alias_count_write(std::sync::Arc::as_ptr(copy) as usize, wanted);
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => {
                u.writing = true;
                self.has_writing_twins.store(true, Ordering::Release);
            }
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.card_kind(card_times::Kind::OwnTwin, 0);
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.card_kind(card_times::Kind::OwnTwin, 0);
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        // A target whose ticket went stale (the title reused or remapped the
        // memory it tiles into) must be re-registered, or the read-back
        // would be dropped as one of memory the texture no longer holds.
        let existing = deferred
            .back_wanted
            .iter_mut()
            .find(|target| target.owner() == resource as usize);
        match existing {
            Some(entry) if !entry.fresh() => {
                if let Some(target) = crate::texback::Target::new(resource) {
                    *entry = target;
                }
            }
            None => deferred.back_wanted.extend(crate::texback::Target::new(resource)),
            Some(_) => {}
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.card_kind(card_times::Kind::OwnTexBack, 0);
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        if !self.has_writing_twins.load(Ordering::Acquire) {
            return;
        }
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        self.has_writing_twins.store(false, Ordering::Release);
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// For tests: whether the list's read-back wants a *fresh* target for
    /// `resource` — one whose ticket has not gone stale. A stale target is
    /// one the title's memory reuse invalidated, which the list must
    /// re-register on the next write of `resource`.
    #[cfg(test)]
    pub(crate) fn back_wanted_fresh(&self, resource: crate::object::This) -> bool {
        self.deferred()
            .back_wanted
            .iter()
            .any(|t| t.owner() == resource as usize && t.fresh())
    }

    /// For tests: how many texture read-backs the list recorded at its close.
    #[cfg(test)]
    pub(crate) fn texture_back_count(&self) -> usize {
        self.deferred().texture_backs.len()
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. Title
    /// textures whose upload is decided at submission (`uploads`,
    /// `crate::texture::prelude_uploads`) are copied into their host copies
    /// here, right before the list runs (Belobug/VIctory-Belobug-AMD
    /// 5d6bd84).
    fn prelude(
        &self,
        uploads: &[(crate::texture::PreludeUpload, bool, Option<std::sync::Arc<crate::texture::UploadBuf>>)],
        submission: u64,
    ) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let steps_fast = submit_steps_fast();
        let detiles = crate::asked_for!("VICTORY_DETILE_ONLY_LISTS").then(|| {
            let d = self.deferred();
            if steps_fast && d.detiles.is_empty() { Vec::new() } else { d.detiles.clone() }
        });
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        if twins.is_empty() && uploads.is_empty() && states.is_empty() {
            if detiles.as_ref().is_none_or(Vec::is_empty) {
                return None;
            }
            DETILE_ONLY_LISTS.fetch_add(1, Ordering::Relaxed);
        }
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            if !steps_fast || left != real {
                u.twin.behind.store(left, Ordering::Relaxed);
            }
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        // The uploads decided at submission: each host copy to the copy
        // destination state, and from there to the state the list starts
        // with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        for (upload, first_upload, _) in uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the
            // card holds of that one is done with before the first upload
            // into this one.
            if *first_upload && crate::pool::is_pooled(&copy.texture) {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = if steps_fast {
                let r = copy.state.load(Ordering::Relaxed);
                if r != *last {
                    copy.state.store(*last, Ordering::Relaxed);
                }
                r
            } else {
                copy.state.swap(*last, Ordering::Relaxed)
            };
            let real = if copying.is_empty() { real } else { copying.get(key).copied().unwrap_or(real) };
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        let detiles = detiles.unwrap_or_else(|| {
            let d = self.deferred();
            if steps_fast && d.detiles.is_empty() { Vec::new() } else { d.detiles.clone() }
        });
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() && detiles.is_empty() {
            return None;
        }
        let mut held = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_none() {
            let kept = if prelude_pool() { PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
            *held = kept.or_else(|| host().and_then(|h| h.make_prelude()).map(|p| (p, now_ms())));
        }
        let Some(((allocator, list), made)) = held.as_mut() else {
            fail(format_args!("no host list for a state prelude"));
        };
        // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew here,
        // before the prelude records again; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1]);
        let (allocator, list) = (&*allocator, &*list);
        // (`VICTORY_CARD_TIMES=1`: the transitions before the first kind are
        // in none, those after the uploads are the uploads'.)
        let mut times = card_times::Stamps::default();
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live. A fresh allocator is new and empty.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                if !aliasing.is_empty() {
                    list.ResourceBarrier(&aliasing);
                }
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    times.kind(list, card_times::Kind::PreludeTwin, 0);
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                // Buffers only: detile before any prelude texture copy reads them.
                for (upload, _, _) in uploads {
                    times.kind(list, card_times::Kind::PreludeDetile, 0);
                    upload.staging().record_detile(list, submission);
                }
                for (upload, _, buf) in uploads {
                    times.kind(list, card_times::Kind::PreludeUpload, 0);
                    upload.record(list, buf.as_deref());
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                // Buffers only: the textures' states above are not touched.
                for staging in &detiles {
                    times.kind(list, card_times::Kind::PreludeDetile, 0);
                    staging.record_detile(list, submission);
                }
                times.close(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        // Sent in this submission, under its lock.
        card_times::unsent(times);
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks that this recording issued a GPU command capable of writing a
    /// buffer (or charging `card_budget` inline), preventing later clamps from
    /// hoisting ahead of it (`VICTORY_CLAMP_AHEAD=1`).
    #[inline]
    pub(crate) fn note_buffer_write(&self) {
        self.buffer_written.store(true, Ordering::Relaxed);
    }

    /// Whether this recording has already issued any buffer-writing command.
    #[inline]
    pub(crate) fn ever_wrote_buffer(&self) -> bool {
        self.buffer_written.load(Ordering::Relaxed)
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.note_buffer_write();
        let mut deferred = self.deferred();
        let copy_dst = dst as usize;
        deferred.placed_written.retain(|(a, b, _)| *b <= copy_dst || *a >= copy_dst.saturating_add(len));
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred.push_step(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .push_step(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .push_step(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().push_step(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred.push_step(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Keeps card-owned (`VICTORY_CARD_OWNER=1`) `shadow` alive until this list
    /// resets without pushing a `Step::Refresh` entry (skips `watch::ask_once`,
    /// `Batch::refresh_front`, and `Shadow::update` completely).
    pub(crate) fn hold_shadow(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let mut deferred = self.deferred();
        if !deferred.held_shadows.iter().any(|s| std::sync::Arc::ptr_eq(s, shadow)) {
            deferred.held_shadows.push(shadow.clone());
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        marked: bool,
    ) {
        self.note_buffer_write();
        let mut deferred = self.deferred();
        if let Some(log) = &mut deferred.batch_writes {
            log.note(address as u64, len as u64);
        }
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len, marked);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred.push_step(Step::GpuWrite(shadow.clone(), address, len, marked));
        }
    }

    /// A batched clamp was recorded: what shaders are declared to write
    /// from here on is noted for [`HostList::batch_written`]
    /// (`VICTORY_INDIRECT_BATCH_BREAK`).
    pub(crate) fn batch_opened(&self) {
        self.deferred().batch_writes = Some(crate::indirect::batch::WriteLog::default());
    }

    /// Shaders of the list write `len` bytes from title `address` on, in
    /// memory no step is deferred for (in-place or write-combined left on
    /// the card).
    pub(crate) fn note_batch_write(&self, address: u64, len: u64) {
        self.note_buffer_write();
        if let Some(log) = &mut self.deferred().batch_writes {
            log.note(address, len);
        }
    }

    /// Whether shaders may have written any of `len` bytes from title
    /// `address` on since the last batched clamp (true if none was noted).
    pub(crate) fn batch_written(&self, address: u64, len: u64) -> bool {
        self.deferred().batch_writes.as_ref().is_none_or(|log| log.touches(address, len))
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.note_buffer_write();
        let write = what.record(dst as usize, bytes);
        self.deferred().writes.push(write);
    }

    /// A mapped upload buffer of at least `size` bytes, alive until the list
    /// is reset: from a pool by size class ([`UPLOAD_SPARE`]), so that it may
    /// hold what an earlier list wrote. Callers write or zero the bytes they
    /// use and copy by offset, never the whole buffer.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if upload_pool_most() > 0 {
            let class = size.max(64 << 10).next_power_of_two();
            let chunk = match take_upload(shared, class) {
                Some(chunk) => chunk,
                None => {
                    count_upload_miss(&SPARE_COUNT, class);
                    let (buffer, data) = if shared { host.shared_buffer(class)? } else { host.upload_buffer(class)? };
                    name(&buffer, || format!("list upload, pooled {class:#x}"));
                    {
                        // SAFETY: a live buffer.
                        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                        Chunk { buffer, data: data as usize, gpu }
                    }
                }
            };
            let out = (chunk.buffer.clone(), chunk.data as *mut u8);
            self.deferred().pooled.push((chunk, class, shared));
            return Some(out);
        }
        let (buffer, data) = if shared { host.shared_buffer(size)? } else { host.upload_buffer(size)? };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, gpu, _, data) = self.scratch_alloc(len, false)?;
        Some((gpu, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, gpu, _, data) = self.scratch_alloc(len, true)?;
        Some((buffer?, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, _, at, data) = self.scratch_alloc(len, true)?;
        Some((buffer?, at, data))
    }

    /// [`HostList::scratch`]: optional cloned buffer (only when `need_buffer`),
    /// GPU virtual address, byte offset in the buffer, and CPU pointer.
    fn scratch_alloc(&self, len: u64, need_buffer: bool) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = if scratch_wb() {
                host.writeback_upload_buffer(len).or_else(|| host.upload_buffer(len))?
            } else {
                host.upload_buffer(len)?
            };
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let out_buf = need_buffer.then(|| buffer.clone());
            self.deferred().hold_upload(buffer, len);
            return Some((out_buf, gpu, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let at = s.used;
        let gpu = chunk.gpu + at;
        let ptr = (chunk.data + at as usize) as *mut u8;
        let out_buf = need_buffer.then(|| chunk.buffer.clone());
        s.used += len;
        Some((out_buf, gpu, at, ptr))
    }

    /// Its submission has landed: the card read its scratch chunks for the
    /// last time, so the next lists may take them now ([`spare_what_fits`])
    /// rather than at its reset, after the bury lag ([`bury_lag`]). Only with
    /// [`scratch_pool`] and [`scratch_at_landing`]; else nothing. The caller
    /// has seen the host fence pass `fence`, the value signalled behind the
    /// flight this list ran in (checked again here: a lost device or a
    /// failed wait gives nothing back). The list is detached
    /// (`crate::list::Detached`): no thread records into it, and it runs no
    /// more before its reset. Not called for an earlier part of a list cut
    /// at its waits: a later part, a later flight, may read its scratch
    /// (`Detached::release_scratch`).
    pub(crate) fn release_scratch(&self, fence: &ID3D12Fence, target: u64) {
        if !scratch_pool() || !scratch_at_landing() {
            return;
        }
        // SAFETY: a plain query on a live fence.
        if !fence_reached(unsafe { fence.GetCompletedValue() }, target) {
            return;
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        (scratch.current, scratch.used) = (0, 0);
        let chunks = std::mem::take(&mut scratch.chunks);
        scratch.chunks = spare_what_fits(chunks);
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// Initializes the list's mapped & device-local budget buffers and returns
    /// the GPU virtual address without recording `zero_card_budget` inline
    /// (`VICTORY_CLAMP_AHEAD=1`). [`HostList::push_hoisted_clamp`] commits the
    /// deferred zeroing once all fallible allocations succeed.
    pub(crate) fn budget_gpu_only(&self) -> Option<u64> {
        let budget = self.budget.get_or_init(Budget::new).as_ref()?;
        let (buffer, offset) = budget.place();
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        // SAFETY: a live buffer; a packed budget lies `offset` into its own.
        Some(unsafe { card.map_or_else(|| buffer.GetGPUVirtualAddress() + offset, |card| card.GetGPUVirtualAddress()) })
    }

    /// Commits a pre-write hoisted clamp (`VICTORY_CLAMP_AHEAD=1`) and queues
    /// the mapped budget read/zero step once per recording.
    pub(crate) fn push_hoisted_clamp(&self, clamp: crate::indirect::HoistedClamp) {
        let data = self.budget.get().and_then(|b| b.as_ref()).map(Budget::data);
        let has_card = self.card_budget.get().and_then(|c| c.as_ref()).is_some();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            if has_card {
                deferred.hoisted_budget_zero = true;
            }
            if let Some(at) = data {
                let notes = Box::new(move || unsafe {
                    let words = at as *mut u32;
                    let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                    MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                    MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                    let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                    BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                    BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                    for k in 0..5 {
                        words.add(k).write_volatile(0);
                    }
                });
                deferred.push_step(Step::Host(notes, (0, 0)));
            }
        }
        deferred.hoisted_clamps.push(clamp);
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        // Any inline clamp (`bound`, `bound_ahead`, or post-write `open_batch`)
        // writes to the list's budget/scratch inline, so no later batch in this
        // recording may be hoisted ahead of `self.list`.
        self.note_buffer_write();
        let fast = crate::heap_marks::indirect_heap_fast();
        if fast && self.budget_zeroed_fast.load(Ordering::Acquire) {
            return Some(self.budget_gpu_fast.load(Ordering::Relaxed));
        }
        // (`VICTORY_BUDGET_PACK=1`: a slot of a shared buffer; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let budget = self.budget.get_or_init(Budget::new).as_ref()?;
        let (buffer, offset) = budget.place();
        let data = budget.data();
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        deferred.had_inline_clamp = true;
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.push_step(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer; a packed budget lies `offset` into its own.
        let gpu = unsafe { card.map_or_else(|| buffer.GetGPUVirtualAddress() + offset, |card| card.GetGPUVirtualAddress()) };
        if fast {
            self.budget_gpu_fast.store(gpu, Ordering::Relaxed);
            self.budget_zeroed_fast.store(true, Ordering::Release);
        }
        Some(gpu)
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        self.card_kind(card_times::Kind::OwnClamp, 0);
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if crate::heap_marks::indirect_heap_fast() {
            if !self.budget_zeroed_fast.load(Ordering::Acquire) {
                return;
            }
        } else {
            let deferred = self.deferred();
            if !deferred.budget_zeroed || (deferred.hoisted_budget_zero && !deferred.had_inline_clamp) {
                return;
            }
        }
        let (Some(Some(card)), Some(Some(budget))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        let (mapped, offset) = budget.place();
        self.card_kind(card_times::Kind::OwnClamp, 0);
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, offset + 4, card, 4, 16);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            let spare = if indirect_pool() {
                BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop()
            } else {
                None
            };
            let buffer = if let Some(spare) = spare {
                BATCH_REUSES.fetch_add(1, Ordering::Relaxed);
                spare
            } else {
                let made = host()?.uav_buffer(BATCH_BYTES)?;
                name(&made, || format!("indirect batches {BATCH_BYTES:#x}"));
                BATCH_LIVE.fetch_add(1, Ordering::Relaxed);
                BatchBuffer(made)
            };
            args.0.push(buffer);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].0.clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        if used == 0 {
            return;
        }
        if crate::heap_marks::indirect_heap_fast() && used <= 8 {
            struct StackBarriers {
                buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 8],
                len: usize,
            }
            impl Drop for StackBarriers {
                fn drop(&mut self) {
                    for slot in &mut self.buf[..self.len] {
                        // SAFETY: initialized in `0..self.len`.
                        unsafe { slot.assume_init_drop() };
                    }
                }
            }
            let mut stack = StackBarriers {
                buf: [const { std::mem::MaybeUninit::uninit() }; 8],
                len: 0,
            };
            for b in &args.0[..used] {
                stack.buf[stack.len].write(transition(
                    &b.0,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                ));
                stack.len += 1;
            }
            // SAFETY: `stack.buf[..stack.len]` are initialized live barriers for
            // buffers this recording left in `INDIRECT_ARGUMENT`.
            unsafe {
                let slice = std::slice::from_raw_parts(stack.buf.as_ptr().cast(), stack.len);
                self.list.ResourceBarrier(slice);
            }
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(&b.0, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        let raw = scratch.as_raw() as usize;
        if crate::heap_marks::indirect_heap_fast() {
            if self.indirect_readable_fast.load(Ordering::Acquire) != raw {
                return;
            }
            self.indirect_readable_fast.store(0, Ordering::Release);
        } else {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != raw {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        let readable = if crate::heap_marks::indirect_heap_fast() {
            self.indirect_readable_fast.load(Ordering::Acquire)
        } else {
            self.deferred().indirect_readable
        };
        if readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        let raw = scratch.as_raw() as usize;
        if crate::heap_marks::indirect_heap_fast() {
            self.indirect_readable_fast.store(raw, Ordering::Release);
        } else {
            self.deferred().indirect_readable = raw;
        }
    }

    /// Holds `object` until the list finishes and is reset.
    pub(crate) fn hold(&self, object: Box<dyn Send>) {
        self.deferred().held.push(object);
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Runs `work` at submission time before this list executes on the card.
    pub(crate) fn at_submit(&self, work: impl Fn() + Send + 'static) {
        self.deferred().push_step(Step::Plane((0, 0), Box::new(work)));
    }

    /// Keeps an FSR depth/motion snapshot alive until this list finishes executing
    /// and resets (Darner PR #139 / `cb2aef4`, GPL-3.0-or-later).
    pub(crate) fn keep_fg_snapshot(&self, snapshot: std::sync::Arc<crate::streamline::FgSnapshot>) {
        self.deferred().fg_snapshots.push(snapshot);
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Record the velocity-pass camera in this list's command order (FSR 4 ML).
    pub(crate) fn record_framegen_camera(
        &self,
        record: impl FnOnce(&mut crate::streamline::fsr::camera::Recording),
    ) {
        record(&mut self.deferred().framegen_camera);
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        if crate::streamline::fsr::ml_active() {
            self.record_framegen_camera(|camera| camera.mark_upscale());
        }
        crate::streamline::discard_pending(self.upscale.swap(id, Ordering::Relaxed));
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.push_step(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().push_step(Step::Host(Box::new(work), (0, 0)));
    }

    /// Runs every `Step::Host` closure queued on this list (simulating list
    /// submission order in unit tests).
    #[cfg(test)]
    pub(crate) fn run_deferred_host_for_test(&self) {
        for step in &self.deferred().copies {
            if let Step::Host(work, _) = step {
                work();
            }
        }
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().push_step(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().push_step(Step::Texture(staging));
    }

    /// The list's copies of a title texture read what the card detiles
    /// from its staging buffer (`crate::gpudetile`): the list's prelude
    /// records the detiling at submission.
    pub(crate) fn detile_first(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().detiles.push(staging);
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        self.has_prelude_uploads.store(true, Ordering::Relaxed);
        let mut deferred = self.deferred();
        deferred.push_step(Step::Texture(upload.staging()));
        deferred.prelude_uploads.push(upload);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy. Their staging buffers are refreshed first (those the
    /// submission's steps left pending). Ported from
    /// Belobug/VIctory-Belobug-AMD 5d6bd84.
    fn prelude_uploads(
        &self,
        batch: &mut Batch,
    ) -> Vec<(crate::texture::PreludeUpload, bool, Option<std::sync::Arc<crate::texture::UploadBuf>>)> {
        if !self.has_prelude_uploads.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        batch.refresh_textures();
        let ready: Vec<_> = waiting
            .into_iter()
            .filter_map(|upload| {
                let res = upload.finish_refresh();
                if upload.was_hoisted() {
                    crate::texture::hoist::own_list(res.is_some());
                }
                res.map(|(first, buf)| (upload, first, buf))
            })
            .collect();
        if ready.iter().any(|(_, _, buf)| buf.is_some()) {
            let mut deferred = self.deferred();
            for (_, _, buf) in &ready {
                if let Some(buf) = buf {
                    deferred.transient_staging.push(buf.clone());
                }
            }
        }
        ready
    }

    /// At submission, before the list's steps: the uploads texture passes of
    /// other lists recorded (`crate::texture::hoist::take`), claimed for this
    /// list's prelude ahead of its own uploads, each with whether it is the
    /// first upload into its host copy. Their staging buffers are refreshed
    /// first, and those claimed are held until the list is reset.
    fn claim_hoisted(
        &self,
        batch: &mut Batch,
        hoisted: Vec<crate::texture::PreludeUpload>,
    ) -> Vec<(crate::texture::PreludeUpload, bool, Option<std::sync::Arc<crate::texture::UploadBuf>>)> {
        for upload in &hoisted {
            let staging = upload.staging();
            if batch.texture_due_staging(&staging) {
                batch.due.push(staging);
            }
        }
        batch.refresh_textures();
        let total = hoisted.len();
        let claimed: Vec<_> = hoisted
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|(first, buf)| (upload, first, buf)))
            .collect();
        crate::texture::hoist::claimed(claimed.len(), total - claimed.len());
        let mut deferred = self.deferred();
        for (upload, _, buf) in &claimed {
            upload.note_hoisted();
            deferred.hoisted_uploads.push(upload.clone());
            if let Some(buf) = buf {
                deferred.transient_staging.push(buf.clone());
            }
        }
        claimed
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        // Hold frame generation off for the presents that show this movie
        // plane; generated frames interpolate the still letterbox edges.
        // Ordinary one-byte UI textures can match Bink's exact `R8_UNORM`
        // luma shape too, so only an open Bink movie may turn this upload into
        // a movie sign; the dedicated upload buffer stays as it was.
        crate::streamline::note_plane_upload();
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.push_step(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool) {
        run_steps(&self.deferred().copies, batch, air, taken, scoped_writes());
    }
}

/// Runs a list's submission-time steps; refreshes go into `batch`.
/// Factored out of [`HostList::run_deferred`] so unit tests can exercise
/// `Step::Copy` and `Step::Run` directly with `scoped` on or off.
fn run_steps(steps: &[Step], batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool, scoped: bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let steps_fast = submit_steps_fast();
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in steps.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    batch.title_wrote_as(scoped, dst, len);
                    // Into a heap's records: the rounds asked for earlier
                    // did not see it (`crate::heap_marks`).
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    crate::port::copied(dst, src, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    if crate::safecopy::wc_stream_fast() {
                        copy_mapped_wc_batch(&[(dst, src, len)]);
                    } else {
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    }
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len)
                        && !touches(air, p.dst, p.dst + p.len)
                        && !touches(&batch.deferred_placed, p.src, p.src + p.len)
                        && !touches(&batch.deferred_placed, p.dst, p.dst + p.len);
                    if !free && p.len > 0 {
                        join_ranges(&mut batch.deferred_placed, [(p.dst, p.dst + p.len)]);
                    }
                    batch.fill();
                    if free {
                        batch.title_wrote_as(scoped, p.dst, p.len);
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    if steps_fast && *len > 0 && batch.fast_covered(std::sync::Arc::as_ptr(shadow) as usize) {
                        continue;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    let is_run = matches!(step, Step::Run(_));
                    if is_run || !steps_fast {
                        batch.fill();
                    }
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if is_run {
                        batch.title_written();
                        // (It may write anywhere, a heap's records too.)
                        if crate::heap_marks::on() {
                            crate::heap_marks::prep_wrote();
                        }
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if is_run {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len, _) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due_staging(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A set hashed with [`AddressHash`].
pub(crate) type FastSet<T> = std::collections::HashSet<T, std::hash::BuildHasherDefault<AddressHash>>;

#[cfg(test)]
thread_local! {
    static FAST_ALLOC_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_FAST_ALLOC=1`: reuse hot-path scratch buffers and skip per-call
/// heap allocations and refcount scans in `crates/victory-gpu` (unset: off,
/// today's path). Read once.
pub(crate) fn fast_alloc() -> bool {
    #[cfg(test)]
    if let Some(over) = FAST_ALLOC_OVERRIDE.get() {
        return over;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_FAST_ALLOC");
        if on {
            tracing::info!("VICTORY_FAST_ALLOC=1: hot-path scratch reuse and zero-alloc fast paths enabled");
        }
        on
    })
}

#[cfg(test)]
pub(crate) fn with_fast_alloc<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = FAST_ALLOC_OVERRIDE.replace(Some(on));
    let out = f();
    FAST_ALLOC_OVERRIDE.set(prev);
    out
}

#[cfg(test)]
thread_local! {
    static SUBMIT_STEPS_FAST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static RELAY_HITCH_FIX_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SUBMIT_STEPS_FAST=1`: opt-in fast path for `victory-submit` step
/// walks and write-watch overlap — peeks `ask_ahead` past `Job::Signal`,
/// met/flight-met waits, and ready `Job::Lists`, reuses `saved_spans`, fuses
/// `refresh_front` without intermediate `Touch`/HashMap allocations, bloom-skips
/// covered `Step::Refresh` entries, indexes `VICTORY_SCOPED_WRITES` invalidations
/// in O(log N + K), keeps `batch.fills` unsplit across `Step::Host`, skips lists
/// without `Step::Placed`/`Step::GpuWrite` in O(1), and uses read-first texture
/// state updates in `HostList::prelude` (unset: off, exact `rel/v2.2-tester` path).
pub(crate) fn submit_steps_fast() -> bool {
    #[cfg(test)]
    if let Some(over) = SUBMIT_STEPS_FAST_OVERRIDE.get() {
        return over;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SUBMIT_STEPS_FAST");
        if on {
            tracing::info!(
                "VICTORY_SUBMIT_STEPS_FAST=1: peek-ahead ask_ahead, fused front/steps bloom-skip, indexed scoped invalidation, and read-first prelude enabled"
            );
        }
        on
    })
}

#[cfg(test)]
pub(crate) fn with_submit_steps_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = SUBMIT_STEPS_FAST_OVERRIDE.replace(Some(on));
    let out = f();
    SUBMIT_STEPS_FAST_OVERRIDE.set(prev);
    out
}

/// `VICTORY_RELAY_HITCH_FIX=1`: opt-in elimination of `remap settles` (6–106 ms)
/// and `relay landing` (15–165 ms) hitches — activates touching-only remap waits
/// with atomic `hand_written` under `LINE` (zero `Why::SettlingOnly` and
/// `Why::HandUnknown` stalls), wakes `LINE_LANDED` immediately after title
/// memory + fence signals + fast `card_done` slot returns, offloads `bury()` +
/// `release_tables()` + excess `send::Memory` & `own` COM drops onto a bounded
/// below-normal `victory-bury` worker off frame cores, and reuses `texback`
/// scratch memory (unset: off, exact `rel/v2.2-tester` path).
pub(crate) fn relay_hitch_fix() -> bool {
    #[cfg(test)]
    if let Some(over) = RELAY_HITCH_FIX_OVERRIDE.get() {
        return over;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RELAY_HITCH_FIX");
        if on {
            tracing::info!(
                "VICTORY_RELAY_HITCH_FIX=1: touching-only remap waits with atomic hand_written, tell-first LINE_LANDED, off-thread below-normal victory-bury, and off-lock send drops enabled"
            );
        }
        on
    })
}

#[cfg(test)]
pub(crate) fn with_relay_hitch_fix<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = RELAY_HITCH_FIX_OVERRIDE.replace(Some(on));
    let out = f();
    RELAY_HITCH_FIX_OVERRIDE.set(prev);
    out
}

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl AddressHash {
    #[inline]
    fn mix(&mut self, n: u64) {
        let h = (self.0.rotate_left(5) ^ n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
}

impl std::hash::Hasher for AddressHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_ne_bytes(chunk.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.mix(n as u64);
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.mix(n);
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.mix(u64::from(n));
    }
    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.mix(u64::from(n));
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.mix(u64::from(n));
    }
    #[inline]
    fn write_i32(&mut self, n: i32) {
        self.mix(n as u32 as u64);
    }
    #[inline]
    fn write_isize(&mut self, n: isize) {
        self.mix(n as usize as u64);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records. In every build: some forty clock
/// reads a submission, for the frame line's split of the submitting thread
/// ([`submit_split_line`]).
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::send_late`]): after one is sent, its
/// flight noted in the line, what settled meanwhile and the landed lists
/// reset and given back.
static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock, before the steps done on the card are planned and
/// flights are looked at (`VICTORY_HEAP_SYNC_FIRST=1`; off by default: after
/// them, as before).
///
/// The submitting thread waited for those rounds at the end of its
/// preparing, 2.7-5.8 ms a frame in the release run 233354 ("ms waited for"
/// on the heaps' records line, 5% of its samples in profile-y-prof60), while
/// the planning ahead of the round's start took 2-4 ms a frame. What
/// changes: the round reads the heaps' pages earlier, by that planning's
/// time. A record the title writes for this submission after submitting it
/// (which the console's card could miss as well) is left to the next round;
/// a submission that waited for flights to land begins another round after
/// the wait, as the round began there saw what they landed.
fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HEAP_SYNC_FIRST"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line, with `VICTORY_ASK_FIRST` (`crate::watch::first`):
/// submissions whose asking was begun beside their first steps; those that
/// made it again after flights were waited for or settled; and those that
/// asked for more where it was made before.
static ASKED_FIRST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Counts into [`SPLIT`], or [`sender::SEND_SPLIT`].
struct Split(std::cell::Cell<std::time::Instant>, &'static [std::sync::atomic::AtomicU64; 16]);

impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()), &SPLIT)
    }

    /// On the thread that sends published submissions.
    fn begin_sending() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()), &sender::SEND_SPLIT)
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        self.1[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build: what its submissions spent where (the parts add up
/// to the first number; refreshes and copies are inside the lists' steps),
/// and its time after each sending.
fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = long_frames::PARTS.drain(&SPLIT, long_frames::enabled()).map(|ns| ns as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let [refused, kept, skipped] = crate::watch::refused_asks().map(|n| n as f64 / frames);
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on several threads, {:.1} one at a time in {:.0} \
         before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the \
         submission lock, {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after the sending {after:.1} (the flight noted, landed lists \
         reset and given back); write-watch askings on all threads the kernel refused {refused:.1}, {kept:.1} more left unasked \
         as refused before (VICTORY_REFUSED_KEEP), {skipped:.1} protected-view queries skipped (VICTORY_WATCH_SKIP_REFUSED)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    let [begun, made_again, more] = [0, 1, 2].map(|i| ASKED_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [direct, kept, mb] = crate::watch::landed_direct_noted().map(|n| n as f64 / frames);
    if begun > 0.0 {
        tracing::info!(
            "the submissions' asking begun beside their first steps, per frame (VICTORY_ASK_FIRST=1): {begun:.1}, {made_again:.1} \
             made again after flights were waited for, {more:.1} asked for more where it was made before, {direct:.1} blocks \
             landed the direct way noted ({kept:.1} while an asking stood, {:.2} MB)",
            mb / 1048576.0
        );
    }
    ask_ahead::log(frames);
    crate::watch::log_ask_fast_stats(frames);
    sender::log_parts(frames);
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests;

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory (or
/// only the refreshes whose copy overlaps what is written, [`scoped_writes`])
/// or gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last overlapping title
    /// write, or due to be, with their title-memory span `[from, to)`.
    textures: ByCopy<(usize, usize)>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// Room for the refreshes and the textures due that a title write leaves
    /// pending ([`Batch::flush_touching`]).
    later: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    later_due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Destinations `[dst, dst + len)` of placed copies deferred to GPU landing
    /// in this submission (`!free`): chained GPU-to-GPU `Step::Placed` copies
    /// touching these ranges also stay `!free` so `prepare(false)` skips CPU reads.
    deferred_placed: Vec<(usize, usize)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// Per copy the submission refreshes, the span of all its refreshes, in
    /// the order the copies first come ([`Batch::copy_spans`]); where each
    /// copy (by address) is in it.
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    spans_at: ByCopy<usize>,
    /// Room for the submission's one asking's ranges, and for
    /// [`Batch::refresh_front`]'s walk over the steps.
    ranges: Vec<(usize, usize)>,
    touches: Vec<Touch>,
    /// Reused scratch for [`front_spans_into`] under `VICTORY_FAST_ALLOC=1`.
    front_at: ByCopy<usize>,
    front_spans: Vec<(usize, usize, usize)>,
    front_given: Vec<u32>,
    /// Under `VICTORY_SUBMIT_STEPS_FAST=1`: 2-bit-per-key 64-bit bloom filter
    /// of shadow keys that may not be covered by `self.ahead` (had a `GpuWrite`
    /// in `refresh_front`, evicted by `invalidate_written`, or hit `flush_one`).
    tainted_bloom: u64,
    /// True once `title_written()` clears `ahead` (disables bloom-skip).
    tainted_all: bool,
    /// Per-slot `(from, to, written_part)` for fused `refresh_front` indexed by
    /// `self.spans_at` (zero `touches` Vec, zero `front_at` HashMap).
    front_bounds: Vec<(usize, usize, u32)>,
    /// Lazily built O(log N + K) interval index over `self.ahead` for scoped
    /// `invalidate_written`: `(from, to, prefix_max_to, key)` sorted by `from`
    /// for spans <= 1 MiB, plus `(from, to, key)` for spans > 1 MiB.
    ahead_idx_built: bool,
    ahead_small: Vec<(usize, usize, usize, usize)>,
    ahead_large: Vec<(usize, usize, usize)>,
    /// Reused incremental range buffers for `VICTORY_WATCH_ASK_FAST=1`.
    own_ranges: Vec<(usize, usize)>,
    joined_carried_ranges: Vec<(usize, usize)>,
    joined_forced_ranges: Vec<(usize, usize)>,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to: some 28 submissions a frame
    /// each made them anew, grown from nothing (hash tables rehashed as
    /// they grew, about 2% of the submitting thread in profile-y-prof60).
    static SPARE_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans_into(
    steps: impl Iterator<Item = Touch>,
    at: &mut ByCopy<usize>,
    spans: &mut Vec<(usize, usize, usize)>,
    given: &mut Vec<u32>,
) {
    at.clear();
    spans.clear();
    given.clear();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
}

fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    front_spans_into(steps, &mut at, &mut spans, &mut given);
    spans
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. The callers stop their walk there instead
    /// (`refresh_ahead`); the tests of [`written_spans`] use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests;

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

impl Batch {
    /// This thread's last one, emptied ([`SPARE_BATCH`]), or a new one.
    fn reused() -> Batch {
        SPARE_BATCH.take().unwrap_or_default()
    }

    /// Emptied (the room kept) for the thread's next submission.
    fn give_back(mut self) {
        self.refreshes.clear();
        self.index.clear();
        self.textures.clear();
        self.due.clear();
        self.later.clear();
        self.later_due.clear();
        self.placed.clear();
        self.deferred_placed.clear();
        self.fills.clear();
        self.ahead.clear();
        self.front = false;
        self.spans.clear();
        self.spans_at.clear();
        self.ranges.clear();
        self.touches.clear();
        self.front_at.clear();
        self.front_spans.clear();
        self.front_given.clear();
        self.tainted_bloom = 0;
        self.tainted_all = false;
        self.front_bounds.clear();
        self.ahead_idx_built = false;
        self.ahead_small.clear();
        self.ahead_large.clear();
        self.own_ranges.clear();
        self.joined_carried_ranges.clear();
        self.joined_forced_ranges.clear();
        SPARE_BATCH.set(Some(self));
    }

    #[inline]
    fn bloom_bits(key: usize) -> u64 {
        let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (1u64 << ((h >> 58) & 63)) | (1u64 << ((h >> 52) & 63))
    }

    #[inline]
    fn taint(&mut self, key: usize) {
        self.tainted_bloom |= Self::bloom_bits(key);
    }

    /// True only when `self.front` is active, `title_written()` has not run,
    /// and `key` was never tainted (no `GpuWrite` in `refresh_front`, never
    /// evicted by `invalidate_written`, never `flush_one`'d) — guaranteeing
    /// `self.ahead` covers every non-zero `Step::Refresh` of `key`.
    #[inline]
    fn fast_covered(&self, key: usize) -> bool {
        if !self.front || self.tainted_all {
            return false;
        }
        let bits = Self::bloom_bits(key);
        (self.tainted_bloom & bits) != bits
    }

    /// Per copy that `runs` refresh, the span of all its refreshes, into
    /// [`Batch::spans`]: the submission's one asking asks about those
    /// ([`crate::watch::ask_once`]), and behind flights those of copies
    /// shaders may be writing are looked at ([`Batch::stale_under_flights`]).
    /// One walk over the steps for both, where there were two, each with a
    /// table of its own.
    fn copy_spans(&mut self, runs: &[&HostList]) {
        self.spans.clear();
        self.spans_at.clear();
        // (Most come several times on end.)
        let mut last = (0, 0);
        for list in runs {
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let at = if last.0 == key && key != 0 {
                    last.1
                } else {
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                        std::collections::hash_map::Entry::Vacant(place) => {
                            place.insert(self.spans.len());
                            self.spans.push((shadow.clone(), from, to));
                            self.spans.len() - 1
                        }
                    }
                };
                last = (key, at);
                let span = &mut self.spans[at];
                (span.1, span.2) = (span.1.min(from), span.2.max(to));
            }
        }
    }

    /// [`Batch::copy_spans`] under `VICTORY_SUBMIT_HOTPATH_V2=1`: uses a
    /// 16-entry direct-mapped stack cache in front of `self.spans_at` so
    /// alternating draw refreshes across the hot shadow set (heaps, CBs,
    /// geometry buffers) avoid thousands of `HashMap::entry` probes per frame
    /// while producing identical `spans` order and bounds.
    fn copy_spans_v2(&mut self, runs: &[&HostList]) {
        self.spans.clear();
        self.spans_at.clear();
        let mut cache = [(0usize, 0usize); 16];
        for list in runs {
            let deferred = list.deferred();
            for step in &deferred.copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (usize::BITS - 4)) & 15;
                let at = if cache[slot].0 == key && key != 0 {
                    cache[slot].1
                } else {
                    let at = match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = self.spans.len();
                            place.insert(idx);
                            self.spans.push((shadow.clone(), from, to));
                            idx
                        }
                    };
                    cache[slot] = (key, at);
                    at
                };
                let span = &mut self.spans[at];
                if from < span.1 {
                    span.1 = from;
                }
                if to > span.2 {
                    span.2 = to;
                }
            }
        }
    }

    /// Extends `self.spans` / `self.spans_at` with `runs` without clearing
    /// existing entries (`VICTORY_WATCH_FAST=1`). Returns the `(from, to)`
    /// ranges of `asked_ahead()` shadows that either grew beyond their existing
    /// span or (when `collect_all_asked` is true, for newly joined lists) every
    /// `asked_ahead()` range in `runs`.
    fn extend_copy_spans(&mut self, runs: &[&HostList], collect_all_asked: bool) -> Vec<(usize, usize)> {
        let mut added = Vec::new();
        let mut last = (0usize, 0usize);
        for list in runs {
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let (at, grew) = if last.0 == key && key != 0 {
                    let span = &mut self.spans[last.1];
                    let grew = from < span.1 || to > span.2;
                    if grew {
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                    }
                    (last.1, grew)
                } else {
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            let idx = *entry.get();
                            let span = &mut self.spans[idx];
                            let grew = from < span.1 || to > span.2;
                            if grew {
                                (span.1, span.2) = (span.1.min(from), span.2.max(to));
                            }
                            (idx, grew)
                        }
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = self.spans.len();
                            place.insert(idx);
                            self.spans.push((shadow.clone(), from, to));
                            (idx, true)
                        }
                    }
                };
                last = (key, at);
                if (grew || collect_all_asked) && shadow.asked_ahead() {
                    if grew {
                        let span = &self.spans[at];
                        added.push((span.1, span.2));
                    } else {
                        added.push((from, to));
                    }
                }
            }
        }
        added
    }

    /// Populates `self.ranges` with the `(from, to)` spans of every shadow in
    /// `self.spans` that is asked ahead.
    fn fill_ranges(&mut self) {
        let Batch { spans, ranges, .. } = self;
        ranges.clear();
        ranges.extend(spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)));
    }

    /// Populates `out` (reusing its allocation) with the `(from, to)` spans of
    /// every shadow in `self.spans` that is asked ahead (`VICTORY_WATCH_ASK_FAST=1`).
    fn fill_ranges_into(&self, out: &mut Vec<(usize, usize)>) {
        out.clear();
        out.reserve(self.spans.len());
        for s in &self.spans {
            if s.0.asked_ahead() {
                out.push((s.1, s.2));
            }
        }
    }

    /// `VICTORY_WATCH_ASK_FAST=1` version of [`Batch::copy_spans`]: reads
    /// pre-collapsed `HostList::refresh_spans` built on recording workers
    /// (falling back to scanning `deferred.copies` for any unclosed list),
    /// fast-pathing the first closed list without duplicate-entry probes.
    fn copy_spans_fast(&mut self, runs: &[&HostList]) {
        self.spans.clear();
        self.spans_at.clear();
        let mut last = (0usize, 0usize);
        for list in runs {
            let rs = list.refresh_spans.lock().unwrap_or_else(|e| e.into_inner());
            if rs.ready {
                if self.spans.is_empty() {
                    self.spans.reserve(rs.spans.len());
                    self.spans_at.reserve(rs.spans.len());
                    for (shadow, from, to) in &rs.spans {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let idx = self.spans.len();
                        self.spans_at.insert(key, idx);
                        self.spans.push((shadow.clone(), *from, *to));
                        last = (key, idx);
                    }
                } else {
                    for (shadow, from, to) in &rs.spans {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), *from, *to));
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        let span = &mut self.spans[at];
                        span.1 = span.1.min(*from);
                        span.2 = span.2.max(*to);
                    }
                }
                continue;
            }
            drop(rs);
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let at = if last.0 == key && key != 0 {
                    last.1
                } else {
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = self.spans.len();
                            place.insert(idx);
                            self.spans.push((shadow.clone(), from, to));
                            idx
                        }
                    }
                };
                last = (key, at);
                let span = &mut self.spans[at];
                span.1 = span.1.min(from);
                span.2 = span.2.max(to);
            }
        }
    }

    fn extend_own_spans_fast(&mut self, runs: &[&HostList]) {
        let Batch { spans, spans_at, own_ranges, .. } = self;
        Self::extend_spans_into(spans, spans_at, runs, false, own_ranges);
    }

    fn extend_joined_carried_fast(&mut self, runs: &[&HostList]) {
        let Batch { spans, spans_at, joined_carried_ranges, .. } = self;
        Self::extend_spans_into(spans, spans_at, runs, false, joined_carried_ranges);
    }

    fn extend_joined_forced_fast(&mut self, runs: &[&HostList]) {
        let Batch { spans, spans_at, joined_forced_ranges, .. } = self;
        Self::extend_spans_into(spans, spans_at, runs, true, joined_forced_ranges);
    }

    /// `VICTORY_WATCH_ASK_FAST=1` zero-alloc version of [`Batch::extend_copy_spans`]:
    /// reads pre-collapsed `HostList::refresh_spans` (fallback `deferred.copies`)
    /// and appends added/expanded `asked_ahead()` ranges directly into `added`.
    fn extend_spans_into(
        spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        spans_at: &mut ByCopy<usize>,
        runs: &[&HostList],
        collect_all_asked: bool,
        added: &mut Vec<(usize, usize)>,
    ) {
        let mut last = (0usize, 0usize);
        for list in runs {
            let rs = list.refresh_spans.lock().unwrap_or_else(|e| e.into_inner());
            if rs.ready {
                for (shadow, from, to) in &rs.spans {
                    let (from, to) = (*from, *to);
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let (at, grew) = if last.0 == key && key != 0 {
                        let span = &mut spans[last.1];
                        let grew = from < span.1 || to > span.2;
                        if grew {
                            span.1 = span.1.min(from);
                            span.2 = span.2.max(to);
                        }
                        (last.1, grew)
                    } else {
                        match spans_at.entry(key) {
                            std::collections::hash_map::Entry::Occupied(entry) => {
                                let idx = *entry.get();
                                let span = &mut spans[idx];
                                let grew = from < span.1 || to > span.2;
                                if grew {
                                    span.1 = span.1.min(from);
                                    span.2 = span.2.max(to);
                                }
                                (idx, grew)
                            }
                            std::collections::hash_map::Entry::Vacant(place) => {
                                let idx = spans.len();
                                place.insert(idx);
                                spans.push((shadow.clone(), from, to));
                                (idx, true)
                            }
                        }
                    };
                    last = (key, at);
                    if (grew || collect_all_asked) && shadow.asked_ahead() {
                        if grew {
                            let span = &spans[at];
                            added.push((span.1, span.2));
                        } else {
                            added.push((from, to));
                        }
                    }
                }
                continue;
            }
            drop(rs);
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let (at, grew) = if last.0 == key && key != 0 {
                    let span = &mut spans[last.1];
                    let grew = from < span.1 || to > span.2;
                    if grew {
                        span.1 = span.1.min(from);
                        span.2 = span.2.max(to);
                    }
                    (last.1, grew)
                } else {
                    match spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            let idx = *entry.get();
                            let span = &mut spans[idx];
                            let grew = from < span.1 || to > span.2;
                            if grew {
                                span.1 = span.1.min(from);
                                span.2 = span.2.max(to);
                            }
                            (idx, grew)
                        }
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = spans.len();
                            place.insert(idx);
                            spans.push((shadow.clone(), from, to));
                            (idx, true)
                        }
                    }
                };
                last = (key, at);
                if (grew || collect_all_asked) && shadow.asked_ahead() {
                    if grew {
                        let span = &spans[at];
                        added.push((span.1, span.2));
                    } else {
                        added.push((from, to));
                    }
                }
            }
        }
    }

    /// [`stale_under_flights`] of the submission's refreshes, from
    /// [`Batch::copy_spans`]: the copies shaders may be writing now, in the
    /// order they first come, with the span of all their refreshes.
    fn stale_under_flights(&self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
        stale_of(self.spans.iter().filter(|s| s.0.writes_pending()).cloned().collect())
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.ahead.get(&key).is_some_and(|&(from, to)| from <= address && end <= to) {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if submit_steps_fast() {
            self.taint(key);
        }
        if !self.front {
            self.ahead.remove(&key);
        }
        let Some(at) = self.index.remove(&key) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        SPLIT[10].fetch_add(1, Ordering::Relaxed);
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let (copied, stats) = if crate::frame_trace::enabled() {
            let (copied, stats) = probe::collect(|| shadow.update(from, to - from));
            (copied, Some((stats, started.elapsed().as_micros() as u64)))
        } else { (shadow.update(from, to - from), None) };
        crate::frame_trace::refresh(started, copied as u64);
        crate::refresh_split::copy_refreshed(started, copied);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        if let Some((stats, refresh_us)) = stats {
            stats.report(refresh_us, from, to, copied);
        }
    }

    /// Brings `[from, to)` of a copy up to date using lock-free
    /// `watch::writes_into_fast` + TLS scratch (`VICTORY_REFRESH_FAST=1`).
    fn update_fast(
        shadow: &crate::shadow::Shadow,
        from: usize,
        to: usize,
        snap: &crate::watch::AheadSnapshot,
    ) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let (copied, stats) = if crate::frame_trace::enabled() {
            let (copied, stats) = probe::collect(|| shadow.update_fast(from, to - from, snap));
            (copied, Some((stats, started.elapsed().as_micros() as u64)))
        } else {
            (shadow.update_fast(from, to - from, snap), None)
        };
        crate::frame_trace::refresh(started, copied as u64);
        crate::refresh_split::copy_refreshed(started, copied);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        if let Some((stats, refresh_us)) = stats {
            stats.report(refresh_us, from, to, copied);
        }
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed, covering `[start, start + len)`).
    fn texture_due_range<T>(&mut self, staging: &std::sync::Arc<T>, start: usize, len: usize) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as *const () as usize;
        self.textures.insert(key, (start, start.saturating_add(len))).is_none()
    }

    #[cfg(test)]
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.texture_due_range(staging, 0, usize::MAX)
    }

    fn texture_due_staging(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        let (start, len) = staging.memory();
        self.texture_due_range(staging, start, len)
    }

    /// Before a step that writes unknown title memory: pending refreshes are
    /// done first, and all cached ahead/texture entries are invalidated.
    fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.textures.clear();
        self.tainted_all = true;
        self.ahead_idx_built = false;
    }

    /// Lazily builds the O(log N + K) interval index over `self.ahead` on the
    /// first scoped title write of a submission (`VICTORY_SUBMIT_STEPS_FAST=1`).
    fn ensure_ahead_index(&mut self) {
        if self.ahead_idx_built {
            return;
        }
        const LARGE_SPAN: usize = 1 << 20;
        self.ahead_small.clear();
        self.ahead_large.clear();
        for (&key, &(from, to)) in &self.ahead {
            if from >= to {
                continue;
            }
            if to - from > LARGE_SPAN {
                self.ahead_large.push((from, to, key));
            } else {
                self.ahead_small.push((from, to, to, key));
            }
        }
        self.ahead_small.sort_unstable_by_key(|e| e.0);
        let mut mx = 0usize;
        for entry in &mut self.ahead_small {
            mx = mx.max(entry.1);
            entry.2 = mx;
        }
        self.ahead_idx_built = true;
    }

    fn evict_ahead_interval(&mut self, q_from: usize, q_to: usize) {
        if q_from >= q_to {
            return;
        }
        let mut i = 0;
        while i < self.ahead_large.len() {
            let (from, to, key) = self.ahead_large[i];
            if from < q_to && q_from < to {
                if self.ahead.remove(&key).is_some() {
                    self.taint(key);
                }
                self.ahead_large.swap_remove(i);
            } else {
                i += 1;
            }
        }
        let mut hi = self.ahead_small.partition_point(|e| e.0 < q_to);
        while hi > 0 {
            hi -= 1;
            let (_, to, prefix_max, key) = self.ahead_small[hi];
            if prefix_max <= q_from {
                break;
            }
            if to > q_from && self.ahead.remove(&key).is_some() {
                self.taint(key);
            }
        }
    }

    /// After a step writes `[dst, dst + len)` (and any physical-page alias blocks
    /// in `aliases`) in title memory: evict only overlapping `ahead` and `textures`.
    fn invalidate_written(&mut self, dst: usize, len: usize, aliases: &[usize]) {
        if len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if submit_steps_fast() {
            if !self.ahead.is_empty() {
                self.ensure_ahead_index();
                self.evict_ahead_interval(dst, end);
                for &alias in aliases {
                    self.evict_ahead_interval(alias, alias.saturating_add(crate::watch::PAGE));
                }
            }
            if !self.textures.is_empty() {
                self.textures.retain(|_, &mut (from, to)| !written_over(from, to, dst, end, aliases));
            }
            return;
        }
        let overlaps = |from: usize, to: usize| written_over(from, to, dst, end, aliases);
        if !self.ahead.is_empty() {
            self.ahead.retain(|_, &mut (from, to)| !overlaps(from, to));
        }
        if !self.textures.is_empty() {
            self.textures.retain(|_, &mut (from, to)| !overlaps(from, to));
        }
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        // The copies refreshed, by address: as the submission's one asking
        // found them, or found here.
        if self.spans.is_empty() {
            self.copy_spans(runs);
        }
        let walk = crate::cpu_counts::wall::span("walk: front touches");
        let mut due = Vec::new();
        let spans: Vec<_> = if submit_steps_fast() {
            self.tainted_bloom = 0;
            self.tainted_all = false;
            self.ahead_idx_built = false;
            let wide_tex = wide_textures();
            let mut any_gpu_write = false;
            for list in runs {
                let d = list.deferred();
                if d.has_step_flag(STEP_GPU_WRITE) {
                    any_gpu_write = true;
                    break;
                }
            }
            if !any_gpu_write {
                if wide_tex {
                    for list in runs {
                        let d = list.deferred();
                        if !d.has_step_flag(STEP_TEXTURE) {
                            continue;
                        }
                        for step in &d.copies {
                            if let Step::Texture(staging) = step
                                && self.texture_due_staging(staging)
                            {
                                due.push(staging.clone());
                            }
                        }
                    }
                }
                self.spans.iter().filter(|s| s.1 < s.2).cloned().collect()
            } else {
                let n_spans = self.spans.len();
                self.front_bounds.clear();
                self.front_bounds.resize(n_spans, (usize::MAX, 0, 0));
                let mut part: u32 = 1;
                let mut last = (0usize, usize::MAX);
                for (n, list) in runs.iter().enumerate() {
                    if parts.contains(&n) {
                        part += 1;
                    }
                    let d = list.deferred();
                    let has_gw = d.has_step_flag(STEP_GPU_WRITE);
                    let has_tex = wide_tex && d.has_step_flag(STEP_TEXTURE);
                    for step in &d.copies {
                        match step {
                            Step::Refresh(shadow, at, len) => {
                                let key = std::sync::Arc::as_ptr(shadow) as usize;
                                let idx = if last.0 == key && last.1 != usize::MAX {
                                    last.1
                                } else if let Some(&i) = self.spans_at.get(&key) {
                                    last = (key, i);
                                    i
                                } else {
                                    self.taint(key);
                                    continue;
                                };
                                let fb = &mut self.front_bounds[idx];
                                if fb.2 != part {
                                    let (from, to) = (*at, *at + *len);
                                    fb.0 = fb.0.min(from);
                                    fb.1 = fb.1.max(to);
                                }
                            }
                            Step::GpuWrite(shadow, ..) if has_gw => {
                                let key = std::sync::Arc::as_ptr(shadow) as usize;
                                self.taint(key);
                                let idx = if last.0 == key && last.1 != usize::MAX {
                                    last.1
                                } else if let Some(&i) = self.spans_at.get(&key) {
                                    last = (key, i);
                                    i
                                } else {
                                    continue;
                                };
                                self.front_bounds[idx].2 = part;
                            }
                            Step::Texture(staging) if has_tex => {
                                if self.texture_due_staging(staging) {
                                    due.push(staging.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut out = Vec::with_capacity(n_spans);
                for (idx, &(from, to, _)) in self.front_bounds.iter().enumerate() {
                    if from < to {
                        out.push((self.spans[idx].0.clone(), from, to));
                    }
                }
                out
            }
        } else {
            self.touches.clear();
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    self.touches.push(Touch::Part);
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, at, len) => {
                            self.touches.push(Touch::Refresh(std::sync::Arc::as_ptr(shadow) as usize, *at, *at + *len));
                        }
                        Step::GpuWrite(shadow, ..) => self.touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        Step::Texture(staging) if wide_textures() => {
                            if self.texture_due_staging(staging) {
                                due.push(staging.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            if fast_alloc() {
                front_spans_into(
                    self.touches.drain(..),
                    &mut self.front_at,
                    &mut self.front_spans,
                    &mut self.front_given,
                );
                let mut out = Vec::with_capacity(self.front_spans.len());
                for &(key, from, to) in &self.front_spans {
                    if let Some(&idx) = self.spans_at.get(&key)
                        && let Some(entry) = self.spans.get(idx)
                    {
                        out.push((entry.0.clone(), from, to));
                    }
                }
                out
            } else {
                let found = front_spans(self.touches.drain(..));
                found
                    .into_iter()
                    .filter_map(|(key, from, to)| Some((self.spans.get(*self.spans_at.get(&key)?)?.0.clone(), from, to)))
                    .collect()
            }
        };
        drop(walk);
        self.front = true;
        for (shadow, from, to) in &spans {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let _split = crate::refresh_split::flush(started);
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        if crate::watch::refresh_fast() {
            const TINY_FAST: usize = 64;
            let mut spans = spans;
            let kept = crate::watch::ahead_is_kept();
            let mut snap = if kept { Some(crate::watch::ahead_snapshot()) } else { None };
            let inline_filtered = spans.len() <= TINY_FAST && due.is_empty();
            if inline_filtered {
                let s = snap.get_or_insert_with(crate::watch::ahead_snapshot);
                let all = spans.len();
                spans.retain(|(shadow, from, to)| !shadow.nothing_new_fast(*from, *to - *from, s));
                let clean = (all - spans.len()) as u64;
                if clean > 0 {
                    FLUSHES[2].fetch_add(clean, Ordering::Relaxed);
                }
            }
            let ahead = spans.len() > 1 && !kept;
            if ahead {
                if fast_alloc() {
                    self.ranges.clear();
                    self.ranges.extend(spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)));
                    crate::watch::ask_ahead(&self.ranges);
                } else {
                    let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
                    crate::watch::ask_ahead(&ranges);
                }
                snap = Some(crate::watch::ahead_snapshot());
            }
            FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
            if !spans.is_empty() || !due.is_empty() {
                let snap = snap.unwrap_or_else(crate::watch::ahead_snapshot);
                let long = if crate::shadow::split_long() { crate::shadow::long_first(&mut spans, |s| s.2 - s.1) } else { 0 };
                let total = spans.len() + due.len();
                let single = long + due.len();
                let check_clean = !inline_filtered;
                crate::shadow::wide_each_fast(total, single, |lo, hi| {
                    let mut local_clean = 0u64;
                    for raw in lo..hi {
                        let i = crate::shadow::front_index(raw, long, due.len());
                        let Some(i) = i.checked_sub(due.len()) else {
                            due[i].refresh();
                            continue;
                        };
                        let (shadow, from, to) = &spans[i];
                        if check_clean && shadow.nothing_new_fast(*from, *to - *from, &snap) {
                            local_clean += 1;
                            continue;
                        }
                        Self::update_fast(shadow, *from, *to, &snap);
                    }
                    if local_clean > 0 {
                        FLUSHES[2].fetch_add(local_clean, Ordering::Relaxed);
                    }
                });
            }
            if ahead {
                crate::watch::ask_ahead_done();
            }
        } else {
            // Those known to copy nothing are said so here, unless they are very
            // many: then beside the others.
            const FEW: usize = 256;
            let mut spans = spans;
            let many = spans.len() > FEW;
            if !many {
                let all = spans.len();
                spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
                FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
            }
            let ahead = spans.len() > 1;
            if ahead {
                if fast_alloc() {
                    self.ranges.clear();
                    self.ranges.extend(spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)));
                    crate::watch::ask_ahead(&self.ranges);
                } else {
                    let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
                    crate::watch::ask_ahead(&ranges);
                }
            }
            FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
            // `VICTORY_REFRESH_SPLIT_LONG`: the long ranges first, ahead of the textures.
            let long = if crate::shadow::split_long() { crate::shadow::long_first(&mut spans, |s| s.2 - s.1) } else { 0 };
            // (The textures one to a thread; the copies as `VICTORY_WIDE_CHUNK` says.)
            crate::shadow::wide_each_from(spans.len() + due.len(), long + due.len(), crate::shadow::wide_chunk(), move |i| {
                // The textures first: they are the longer pieces (but long ranges).
                let i = crate::shadow::front_index(i, long, due.len());
                let Some(i) = i.checked_sub(due.len()) else {
                    due[i].refresh();
                    return;
                };
                let (shadow, from, to) = &spans[i];
                if many && shadow.nothing_new(*from, *to - *from) {
                    FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Self::update(shadow, *from, *to);
            });
            if ahead {
                crate::watch::ask_ahead_done();
            }
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [
            PREPARING[0].load(Ordering::Relaxed).saturating_sub(before[0]),
            PREPARING[2].load(Ordering::Relaxed).saturating_sub(before[1]),
        ];
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        self.tainted_bloom = 0;
        self.tainted_all = false;
        self.ahead_idx_built = false;
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let mut due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        // `VICTORY_REFRESH_SPLIT_LONG`: the long ranges first.
        if crate::shadow::split_long() {
            crate::shadow::long_first(&mut due, |d| d.2 - d.1);
        }
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        let started = std::time::Instant::now();
        let _split = crate::refresh_split::flush(started);
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        let fast = crate::safecopy::fast_copies();
        let mt = crate::safecopy::copies_mt();
        let wc_fast = crate::safecopy::wc_stream_fast();
        if fast || mt || wc_fast {
            coalesce_fills(&mut self.fills);
        }
        if mt {
            let total_bytes: usize = self.fills.iter().map(|&(_, _, len)| len).sum();
            if self.fills.len() < 16 && total_bytes < (64 << 10) {
                if wc_fast {
                    copy_mapped_wc_batch(&self.fills);
                    self.fills.clear();
                } else {
                    for (dst, src, len) in self.fills.drain(..) {
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    }
                }
            } else {
                let fills = std::mem::take(&mut self.fills);
                let workers = crate::shadow::wide_threads_count() + 1;
                let (pieces, tasks) = pack_fill_tasks_mt(&fills, workers);
                if tasks.len() > 1 {
                    crate::shadow::wide_each(tasks.len(), move |i| {
                        let (lo, hi) = tasks[i];
                        if wc_fast {
                            copy_mapped_wc_batch(&pieces[lo..hi]);
                        } else {
                            for &(dst, src, len) in &pieces[lo..hi] {
                                copy_mapped(dst as *mut u8, src as *const u8, len, false);
                            }
                        }
                    });
                } else if wc_fast {
                    copy_mapped_wc_batch(&pieces);
                } else {
                    for (dst, src, len) in pieces {
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    }
                }
            }
        } else if wc_fast {
            if self.fills.len() < FEW {
                copy_mapped_wc_batch(&self.fills);
                self.fills.clear();
            } else {
                let fills = std::mem::take(&mut self.fills);
                crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                    let lo = i * PART;
                    let hi = (lo + PART).min(fills.len());
                    copy_mapped_wc_batch(&fills[lo..hi]);
                });
            }
        } else if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.is_empty() {
            return;
        }
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    fn flush(&mut self) {
        self.refresh_textures();
        self.flush_refreshes();
    }

    /// Before a step of the submission writes `[dst, dst + len)` of title
    /// memory (a title buffer copy, a copy at its place): what is pending and
    /// reads that memory is done first, and only what stood for that memory
    /// is forgotten ([`scoped_writes`]; off: everything, as
    /// [`Batch::title_written`]).
    #[cfg(test)]
    fn title_wrote(&mut self, dst: usize, len: usize) {
        self.title_wrote_as(scoped_writes(), dst, len);
    }

    fn title_wrote_as(&mut self, scoped: bool, dst: usize, len: usize) {
        if !scoped {
            self.title_written();
            return;
        }
        let Some(aliases) = crate::watch::elsewhere_blocks(dst, len) else {
            self.title_written();
            return;
        };
        self.flush_touching(dst, len, &aliases);
        let (ahead, textures) = (self.ahead.len(), self.textures.len());
        self.invalidate_written(dst, len, &aliases);
        SCOPED[0].fetch_add(1, Ordering::Relaxed);
        SCOPED[3].fetch_add(self.ahead.len() as u64, Ordering::Relaxed);
        SCOPED[4].fetch_add((ahead - self.ahead.len()) as u64, Ordering::Relaxed);
        SCOPED[5].fetch_add(self.textures.len() as u64, Ordering::Relaxed);
        SCOPED[6].fetch_add((textures - self.textures.len()) as u64, Ordering::Relaxed);
    }

    /// The pending refreshes and textures whose copy or memory lies (in
    /// whole or in part) in `[dst, dst + len)` or in one of the blocks
    /// `aliases` (the same physical pages at other addresses) are done; the
    /// others stay pending for a later flush. A copy is judged by its whole
    /// span, not by the range asked of it: a refresh reads title memory and
    /// writes the host copy inside that span only (`Shadow::update` clamps to
    /// it), so one whose span the write misses copies the same bytes before
    /// the write as after it.
    fn flush_touching(&mut self, dst: usize, len: usize, aliases: &[usize]) {
        let end = dst.saturating_add(len);
        if !self.due.is_empty() {
            let any_due = self.due.iter().any(|staging| {
                let (at, n) = staging.memory();
                written_over(at, at.saturating_add(n), dst, end, aliases)
            });
            if !any_due {
                SCOPED[7].fetch_add(self.due.len() as u64, Ordering::Relaxed);
            } else {
                let mut later_due = std::mem::take(&mut self.later_due);
                later_due.extend(self.due.extract_if(.., |staging| {
                    let (at, n) = staging.memory();
                    !written_over(at, at.saturating_add(n), dst, end, aliases)
                }));
                SCOPED[7].fetch_add(later_due.len() as u64, Ordering::Relaxed);
                self.refresh_textures();
                self.due.append(&mut later_due);
                self.later_due = later_due;
            }
        }
        if self.refreshes.is_empty() {
            return;
        }
        let any_refresh = self.refreshes.iter().any(|(shadow, _, _)| {
            let (start, bytes) = shadow.span();
            let start = start as usize;
            written_over(start, start.saturating_add(bytes as usize), dst, end, aliases)
        });
        if !any_refresh {
            SCOPED[2].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            return;
        }
        let mut later = std::mem::take(&mut self.later);
        later.extend(self.refreshes.extract_if(.., |(shadow, _, _)| {
            let (start, bytes) = shadow.span();
            let start = start as usize;
            !written_over(start, start.saturating_add(bytes as usize), dst, end, aliases)
        }));
        SCOPED[1].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
        SCOPED[2].fetch_add(later.len() as u64, Ordering::Relaxed);
        self.flush_refreshes();
        self.refreshes.append(&mut later);
        self.later = later;
        for (at, (shadow, _, _)) in self.refreshes.iter().enumerate() {
            self.index.insert(std::sync::Arc::as_ptr(shadow) as usize, at);
        }
    }

    /// The pending refreshes are done (a flush, if there are any).
    fn flush_refreshes(&mut self) {
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        let _split = crate::refresh_split::flush(began);
        self.flush_all();
        SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
    }

    fn flush_all(&mut self) {
        if crate::watch::refresh_fast() && crate::watch::light() {
            const TINY_FAST: usize = 64;
            let kept = crate::watch::ahead_is_kept();
            let mut snap = if kept { Some(crate::watch::ahead_snapshot()) } else { None };
            let inline_filtered = self.refreshes.len() <= TINY_FAST;
            if inline_filtered {
                let started = std::time::Instant::now();
                let s = snap.get_or_insert_with(crate::watch::ahead_snapshot);
                let all = self.refreshes.len();
                self.refreshes.retain(|(shadow, from, to)| !shadow.nothing_new_fast(*from, *to - *from, s));
                PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                let clean = (all - self.refreshes.len()) as u64;
                if clean > 0 {
                    FLUSHES[2].fetch_add(clean, Ordering::Relaxed);
                }
            }
            let ahead = self.refreshes.len() > 1 && !kept;
            if ahead {
                let started = std::time::Instant::now();
                let ranges: Vec<(usize, usize)> = self
                    .refreshes
                    .iter()
                    .filter(|r| r.0.asked_ahead())
                    .map(|r| (r.1, r.2))
                    .collect();
                crate::watch::ask_ahead(&ranges);
                PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                snap = Some(crate::watch::ahead_snapshot());
            }
            if !self.refreshes.is_empty() {
                let snap = snap.unwrap_or_else(crate::watch::ahead_snapshot);
                if wide_refresh() && self.refreshes.len() >= 4 {
                    let started = std::time::Instant::now();
                    let before = PREPARING[0].load(Ordering::Relaxed);
                    FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
                    let long = if crate::shadow::split_long() {
                        crate::shadow::long_first(&mut self.refreshes, |r| r.2 - r.1)
                    } else {
                        0
                    };
                    let check_clean = !inline_filtered;
                    let refreshes = &self.refreshes;
                    crate::shadow::wide_each_fast(refreshes.len(), long, |lo, hi| {
                        let mut local_clean = 0u64;
                        for (shadow, from, to) in &refreshes[lo..hi] {
                            if check_clean && shadow.nothing_new_fast(*from, *to - *from, &snap) {
                                local_clean += 1;
                                continue;
                            }
                            Self::update_fast(shadow, *from, *to, &snap);
                        }
                        if local_clean > 0 {
                            FLUSHES[2].fetch_add(local_clean, Ordering::Relaxed);
                        }
                    });
                    self.refreshes.clear();
                    let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
                    PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
                } else {
                    for (shadow, from, to) in self.refreshes.drain(..) {
                        Self::update_fast(&shadow, from, to, &snap);
                    }
                }
            }
            if ahead {
                crate::watch::ask_ahead_done();
            }
            return;
        }
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        if light && self.refreshes.len() <= FEW {
            let started = std::time::Instant::now();
            let all = self.refreshes.len();
            self.refreshes.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            // `VICTORY_REFRESH_SPLIT_LONG`: the long ranges first.
            let long = if crate::shadow::split_long() { crate::shadow::long_first(&mut self.refreshes, |r| r.2 - r.1) } else { 0 };
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                crate::shadow::wide_each_from(refreshes.len(), long, crate::shadow::wide_chunk(), move |i| {
                    let (shadow, from, to) = &refreshes[i];
                    if refreshes.len() > FEW && shadow.nothing_new(*from, *to - *from) {
                        FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Self::update(shadow, *from, *to);
                });
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Coalesces strictly contiguous `(dst, src, len)` upload fills in place
/// (`VICTORY_FAST_COPIES=1`), dropping zero-length fills and merging adjacent
/// pairs where `prev.dst + prev.len == cur.dst && prev.src + prev.len == cur.src`.
fn coalesce_fills(fills: &mut Vec<(usize, usize, usize)>) {
    if fills.len() <= 1 {
        fills.retain(|&(_, _, len)| len > 0);
        return;
    }
    let mut write = 0usize;
    for read in 0..fills.len() {
        let (dst, src, len) = fills[read];
        if len == 0 {
            continue;
        }
        if write > 0 {
            let prev = &mut fills[write - 1];
            if prev.0.checked_add(prev.2) == Some(dst) && prev.1.checked_add(prev.2) == Some(src) {
                prev.2 += len;
                continue;
            }
        }
        fills[write] = (dst, src, len);
        write += 1;
    }
    fills.truncate(write);
}

/// Splits large upload fills and packs small ones into byte-balanced parallel
/// tasks (`VICTORY_COPIES_MT=1`), targeting `total / (workers * 3)` clamped to
/// `[16 KiB, 64 KiB]` (at most 32 fills per task) so both large single uploads
/// and medium fill batches spread evenly across cores.
fn pack_fill_tasks_mt(fills: &[(usize, usize, usize)], workers: usize) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    const MAX_FILLS_PER_TASK: usize = 32;
    let total_bytes: usize = fills.iter().map(|&(_, _, len)| len).sum();
    let target = (total_bytes / (workers.max(1) * 3)).clamp(16 << 10, 64 << 10);
    let mut pieces = Vec::with_capacity(fills.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut dst, mut src, mut len) in fills {
        if len == 0 {
            continue;
        }
        while len > target {
            if pieces.len() > task_start {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((dst, src, target));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            dst += target;
            src += target;
            len -= target;
        }
        if len > 0 {
            let task_count = pieces.len() - task_start;
            if task_count > 0 && (task_bytes + len > target || task_count >= MAX_FILLS_PER_TASK) {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((dst, src, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
    (pieces, tasks)
}

/// Whether `[from, to)` meets the title memory a step writes, `[dst, end)`,
/// or one of the 64 KiB blocks `aliases` that show the same physical pages
/// at other addresses ([`crate::watch::elsewhere_blocks`]).
/// Empty ranges (`from >= to` or `dst >= end`) never overlap.
fn written_over(from: usize, to: usize, dst: usize, end: usize, aliases: &[usize]) -> bool {
    if from >= to {
        return false;
    }
    (dst < end && from < end && dst < to)
        || aliases.iter().any(|&other| {
            let alias_end = other.saturating_add(crate::watch::PAGE);
            other < alias_end && from < alias_end && other < to
        })
}

/// Whether a step of a submission that writes a known range of title memory
/// (a title buffer copy, a copy at its place) has only the pending refreshes
/// and textures that read that memory done before it, and forgets only the
/// copies refreshed ahead and the textures checked that lie there
/// ([`Batch::title_wrote_as`]; off when unset, `VICTORY_SCOPED_WRITES=1` to
/// enable). Work of ours that may write anywhere (`Step::Run`) still has
/// everything done and forgotten before it.
///
/// Ported from Darner `02c8969` (`DARNER_SCOPED_WRITES`, Darner contributors).
fn scoped_writes() -> bool {
    crate::asked_for!("VICTORY_SCOPED_WRITES")
}

/// Since the last frame-rate line, of the steps [`scoped_writes`] looks at:
/// the steps; pending refreshes done before them as they read what is
/// written, and those left for a later flush; copies refreshed ahead that
/// stood past them and those forgotten; textures checked that stood past
/// them and those forgotten; textures due left for a later flush.
static SCOPED: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`SCOPED`]'s line, per frame (none while no step was looked at).
fn scoped_line(frames: f64) {
    let n: [f64; 8] = std::array::from_fn(|i| SCOPED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if n[0] <= 0.0 {
        return;
    }
    tracing::info!(
        "title writes among the steps per frame (VICTORY_SCOPED_WRITES is on): {:.1}; before them {:.1} pending refreshes done \
         as they read what is written, {:.1} left for a later flush; past them {:.1} copies refreshed ahead stood ({:.1} \
         forgotten), {:.1} textures checked stood ({:.1} forgotten), {:.1} textures due left for a later flush",
        n[0],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
    );
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded, and it
        // must be a mapping of the host's.
        crate::watch::materialize(dst as usize, len);
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = probe::measure(Phase::Mapped, len, || read(src, dst, len)) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// Batched fault-safe copy of title memory ranges into Write-Combined host
/// upload memory (`VICTORY_WC_STREAM_FAST=1`, `title_dst = false`): hoists
/// virtual-view and `safecopy::on` checks once per batch, uses inline AVX2
/// `< 4 KiB` and fault-safe `vmovntdq` `>= 4 KiB` with ONE `_mm_sfence()` per
/// batch, and falls back to `read_sparse`/`read_pieces` only on an actual page
/// fault.
pub(crate) fn copy_mapped_wc_batch(ranges: &[(usize, usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() != 0 {
        for &(dst, src, len) in ranges {
            copy_mapped(dst as *mut u8, src as *const u8, len, false);
        }
        return;
    }
    if crate::watch::has_virtual_views() || !crate::safecopy::on() {
        for &(dst, src, len) in ranges {
            copy_mapped(dst as *mut u8, src as *const u8, len, false);
        }
        return;
    }
    // SAFETY: each `dst` is host upload memory owned by this submission;
    // `safecopy::on()` installed VEH so any unreadable title page invokes
    // the fallback closure after `sfence`.
    unsafe {
        crate::safecopy::copy_batch_wc(ranges, |dst, src, len| {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Fallbacks, 1);
            #[cfg(feature = "diagnostics")]
            let sparse = std::time::Instant::now();
            if len >= 64 << 10 {
                read_sparse(src, dst, len);
            } else {
                read_pieces(src, dst, len);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
        });
    }
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // A view in the runtime's books alone (`VICTORY_SOFT_VIEWS`) is a
        // placeholder to the host, which would have it read as zeros: its
        // bytes come from the pages, and the host is asked only about what
        // lies before the next such view.
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at as usize, to, remaining);
            if from_pages && n != 0 {
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = probe::measure(Phase::Query, 0, || unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) });
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(plain);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    read_there_with(src, dst, crate::texture::mixed_gaps())
}

pub(crate) fn read_there_with(src: *const u8, dst: &mut [u8], mixed: bool) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut read_part = |at: usize, n: usize| {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            return;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    };
    let mut next = start;
    let runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        read_part(start, len);
        return got;
    }
    for (at, n) in runs {
        // The view map only covers physical views. Ordinary committed
        // memory may occupy any gap, including before the first view.
        if mixed && at > next {
            crate::texture::MIXED_GAPS.fetch_add(1, Ordering::Relaxed);
            read_part(next, at - next);
        }
        read_part(at, n);
        next = at + n;
    }
    if mixed && next - start < len {
        crate::texture::MIXED_GAPS.fetch_add(1, Ordering::Relaxed);
        read_part(next, len - (next - start));
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // read from their pages, and stay as they are: no view of the host's is
    // made for our reading. What lies between them is read as before.
    if let Some(soft) = crate::watch::soft() {
        let mut done = 0;
        while done < len {
            let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
            let (mut from_pages, mut n) = probe::measure(Phase::SoftRead, len-done, || (soft.read)(at as usize, to, len - done));
            if !from_pages && n != 0 && !probe::measure(Phase::PlainRead, n, || read_plain(at, to, n)) {
                // (Mapped so between the question and the read: once more.)
                (from_pages, n) = (soft.read)(at as usize, to, len - done);
                if !from_pages {
                    return false;
                }
            }
            if n == 0 {
                return false;
            }
            done += n;
        }
        return true;
    }
    // (The kernel's read does not fault into the handler that makes lazily
    // mapped title memory real.)
    crate::watch::materialize(src as usize, len);
    probe::measure(Phase::PlainRead, len, || read_plain(src, dst, len))
}

/// [`read`] of memory the host has mapped, or has not.
fn read_plain(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::materialize(dst as usize, len);
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

/// Bounded size-classed pool for `D3D12_HEAP_TYPE_READBACK` buffers used by
/// [`Host::read_back_buffer`] (ocean/water texture readbacks + deferred copy
/// readbacks). Eliminates 420–1,152/sec `CreateCommittedResource` calls on
/// `victory-list-*` / `victory-submit` while keeping host RAM strictly capped.
const READBACK_POOL_MIN_CLASS: u64 = 64 << 10;
const READBACK_POOL_MAX_ITEM: u64 = 8 << 20;
const READBACK_POOL_MAX_BYTES: u64 = 32 << 20;
const READBACK_POOL_MAX_PER_CLASS: usize = 32;
const READBACK_POOL_PRESSURE_FLOOR: u64 = 4 << 20;

/// Returns the power-of-two size class for a readback buffer of `size` bytes,
/// or `None` if `size` exceeds [`READBACK_POOL_MAX_ITEM`] (allocated unpooled).
fn read_back_size_class(size: u64) -> Option<u64> {
    let need = size.max(1);
    if need > READBACK_POOL_MAX_ITEM {
        return None;
    }
    Some(need.max(READBACK_POOL_MIN_CLASS).next_power_of_two())
}

struct ReadbackPoolState<T> {
    bytes: u64,
    /// `(device_key, size_class, buffers)`
    buckets: Vec<(usize, u64, Vec<T>)>,
}

impl<T> ReadbackPoolState<T> {
    const fn new() -> Self {
        Self { bytes: 0, buckets: Vec::new() }
    }

    fn take(&mut self, device: usize, class: u64) -> Option<T> {
        let (_, _, list) = self.buckets.iter_mut().find(|(d, c, _)| *d == device && *c == class)?;
        let item = list.pop()?;
        self.bytes = self.bytes.saturating_sub(class);
        Some(item)
    }

    /// Returns `None` if kept in the pool, or `Some(item)` if rejected by
    /// pool bounds so the caller drops it outside the mutex.
    fn give(&mut self, device: usize, class: u64, item: T) -> Option<T> {
        if !(READBACK_POOL_MIN_CLASS..=READBACK_POOL_MAX_ITEM).contains(&class) || !class.is_power_of_two() {
            return Some(item);
        }
        if self.bytes.saturating_add(class) > READBACK_POOL_MAX_BYTES {
            return Some(item);
        }
        if let Some((_, _, list)) = self.buckets.iter_mut().find(|(d, c, _)| *d == device && *c == class) {
            if list.len() >= READBACK_POOL_MAX_PER_CLASS {
                return Some(item);
            }
            list.push(item);
        } else {
            self.buckets.push((device, class, vec![item]));
        }
        self.bytes += class;
        None
    }

    /// Drains up to `max_drop` oldest buffers until pooled bytes `<= floor`.
    fn trim(&mut self, floor: u64, max_drop: usize) -> Vec<T> {
        let mut freed = Vec::new();
        if self.bytes <= floor || max_drop == 0 {
            return freed;
        }
        for (_, class, list) in &mut self.buckets {
            while self.bytes > floor && !list.is_empty() && freed.len() < max_drop {
                freed.push(list.remove(0));
                self.bytes = self.bytes.saturating_sub(*class);
            }
            if self.bytes <= floor || freed.len() >= max_drop {
                break;
            }
        }
        self.buckets.retain(|(_, _, list)| !list.is_empty());
        freed
    }
}

static READBACK_SPARE: Mutex<ReadbackPoolState<ID3D12Resource>> = Mutex::new(ReadbackPoolState::new());

fn give_read_back_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let Some(device) = host_made().map(|h| h.device.as_raw() as usize) else {
        return;
    };
    let mut rejected = Vec::new();
    {
        let mut pool = READBACK_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for buf in buffers {
            if references(&buf) != 1 {
                rejected.push(buf);
                continue;
            }
            // SAFETY: valid D3D12 buffer resource.
            let width = unsafe { buf.GetDesc().Width };
            if let Some(overflow) = pool.give(device, width, buf) {
                rejected.push(overflow);
            }
        }
    }
    drop(rejected);
}

fn trim_spare_readbacks() {
    const MAX_PER_SWEEP: usize = 8;
    let critical = crate::residency::critical_commit();
    let floor = if keeps_under_pressure() {
        READBACK_POOL_MAX_BYTES
    } else if !critical {
        READBACK_POOL_PRESSURE_FLOOR
    } else {
        0
    };
    let freed = {
        let mut pool = READBACK_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim(floor, MAX_PER_SWEEP)
    };
    sweeper::drop_paced("the pressure trims", freed, 2);
}

#[cfg(test)]
#[test]
fn readback_pool_size_classes_caps_and_trims() {
    assert_eq!(read_back_size_class(1), Some(64 << 10));
    assert_eq!(read_back_size_class(4096), Some(64 << 10));
    assert_eq!(read_back_size_class(32 << 10), Some(64 << 10));
    assert_eq!(read_back_size_class(64 << 10), Some(64 << 10));
    assert_eq!(read_back_size_class(256 << 10), Some(256 << 10));
    assert_eq!(read_back_size_class(256 * 1024 + 1), Some(512 << 10));
    assert_eq!(read_back_size_class(8 << 20), Some(8 << 20));
    assert_eq!(read_back_size_class((8 << 20) + 1), None);

    let mut pool = ReadbackPoolState::<u32>::new();
    assert!(pool.give(1, 256 << 10, 10).is_none());
    assert!(pool.give(1, 256 << 10, 11).is_none());
    assert!(pool.give(2, 256 << 10, 20).is_none());
    assert_eq!(pool.bytes, 3 * (256 << 10));
    // Device isolation: device 1 pops LIFO without touching device 2.
    assert_eq!(pool.take(1, 256 << 10), Some(11));
    assert_eq!(pool.take(1, 256 << 10), Some(10));
    assert_eq!(pool.take(1, 256 << 10), None);
    assert_eq!(pool.take(2, 256 << 10), Some(20));
    assert_eq!(pool.bytes, 0);

    // Total bytes cap (32 MiB = 4 * 8 MiB): 5th 8 MiB buffer is rejected.
    for i in 0..4 {
        assert!(pool.give(1, 8 << 20, i).is_none());
    }
    assert_eq!(pool.give(1, 8 << 20, 99), Some(99));
    // Paced trim drops at most max_drop items.
    let trimmed = pool.trim(0, 2);
    assert_eq!(trimmed, vec![0, 1]);
    assert_eq!(pool.bytes, 16 << 20);
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need. Pooled by power-of-two size class
    /// up to [`READBACK_POOL_MAX_ITEM`] (`READBACK_SPARE`).
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let class = read_back_size_class(size);
        let width = class.unwrap_or_else(|| size.max(1));
        if let Some(class) = class {
            let device = self.device.as_raw() as usize;
            if let Some(reused) = READBACK_SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(device, class) {
                return Some(reused);
            }
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, width, "no read-back buffer");
                None
            }
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Upload, size) {
            return Some(cut);
        }
        self.upload_buffer_own(size)
    }

    /// [`Host::upload_buffer`] as an allocation of its own.
    pub(crate) fn upload_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // Read once, so that the flag and the wait agree for this buffer.
        let wait = wait_resident_uploads();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    if wait { buffer_not_resident() } else { D3D12_HEAP_FLAG_NONE },
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if wait {
                        buffer_resident(&self.device, b)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        if made.is_ok() && !wait && wait_resident_buffers() {
            upload_unwaited(size);
        }
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// CPU-cached (`WRITE_BACK`, `L0`) read-only GPU buffer in `COMMON` state
    /// (implicitly promotable to `COPY_SOURCE` / `SRV` / `CBV` and decaying
    /// back to `COMMON` after each submission). Lets CPU upload fills hit L3
    /// cache instead of bypassing it through write-combined `UPLOAD` memory.
    pub(crate) fn writeback_upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // Read once, so that the flag and the wait agree for this buffer
        // (matching `upload_buffer_own`: honor `VICTORY_WAIT_RESIDENT_UPLOADS=0`).
        let wait = wait_resident_uploads();
        // SAFETY: plain creation and mapping of a CPU write-back L0 buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    if wait { buffer_not_resident() } else { D3D12_HEAP_FLAG_NONE },
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if wait {
                        buffer_resident(&self.device, b)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        if made.is_ok() && !wait && wait_resident_buffers() {
            upload_unwaited(size);
        }
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a write-back upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no write-back upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

/// Whether our swap chain's Present is called on a thread of its own
/// (`VICTORY_PRESENT_THREAD=1`), with DLSS Frame Generation only.
///
/// Frame generation paces what it shows by sleeping in the present call:
/// 9-17 ms of every frame, 37 % of the samples of the thread that prepares
/// the submissions, which presents in the line after them (RTX 4070, Series X
/// 1440p, 2x: that thread worked 40.7 ms of a 41.8 ms frame, 25.4 of them
/// preparing). On a thread of its own the sleep runs beside the next frame's
/// preparing.
///
/// What orders the two: everything the present needs on the queue is sent
/// by the submitting thread before it goes on (the copy into the back buffer,
/// and the tagged textures copied by Streamline into that same list,
/// [`crate::streamline::present_begins`] with a list); only the call goes to
/// the thread, and the next present (or a resize) waits until it has
/// returned ([`present_idle`]).
fn present_thread() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_PRESENT_THREAD").is_ok_and(|v| v.trim() == "1");
        tracing::info!(
            on,
            "presents on a thread of their own with DLSS Frame Generation (VICTORY_PRESENT_THREAD)"
        );
        on
    })
}

/// A present handed to the present thread.
struct PresentCall {
    chain: IDXGISwapChain3,
    tearing: bool,
    frame: u64,
    presenting: Option<crate::streamline::Presenting>,
}

// SAFETY: the swap chain is used by one thread at a time: the present thread
// between the hand-over and [`present_idle`], the submitting thread otherwise.
unsafe impl Send for PresentCall {}

/// The present thread: its line, and presents handed over and done.
struct PresentWorker {
    line: Mutex<std::sync::mpsc::Sender<PresentCall>>,
    handed: std::sync::atomic::AtomicU64,
    done: Mutex<u64>,
    finished: std::sync::Condvar,
}

static PRESENT_WORKER: OnceLock<PresentWorker> = OnceLock::new();

/// A present that may tear was refused on the present thread: the rest of
/// the run presents at the next refresh.
static PRESENT_TEARING_REFUSED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The present call of `call`, its markers and what frame generation says
/// after it.
fn present_now(call: PresentCall) {
    static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let wall_start = crate::cpu_counts::enabled().then(Instant::now);
    let lf_on = long_frames::enabled();
    let sl_pre = lf_on.then(std::time::Instant::now);
    crate::streamline::present_start(&call.presenting);
    let measured = lf_on.then(std::time::Instant::now);
    let called = crate::streamline::present_called(&call.presenting);
    long_frames::streamline(sl_pre);
    let flags = if call.tearing {
        DXGI_PRESENT_ALLOW_TEARING
    } else {
        DXGI_PRESENT(0)
    };
    // SAFETY: our swap chain; its back buffer was filled by lists sent before.
    crate::frame_trace::mark("dxgi.begin", call.frame, 0);
    let dxgi_start = wall_start.map(|_| Instant::now());
    let lf_dxgi = lf_on.then(std::time::Instant::now);
    let shown = unsafe { call.chain.Present(0, flags) };
    crate::frame_trace::mark("dxgi.end", call.frame, 0);
    if shown.is_err() && call.tearing {
        tracing::warn!(code = %shown, frame = call.frame, "a present shown at once was refused; presenting at the next refresh for the rest of the run");
        PRESENT_TEARING_REFUSED.store(true, Ordering::Relaxed);
        // SAFETY: as above.
        crate::frame_trace::mark("dxgi.retry.begin", call.frame, 0);
        let _ = unsafe { call.chain.Present(0, DXGI_PRESENT(0)) };
        crate::frame_trace::mark("dxgi.retry.end", call.frame, 0);
    } else if shown.is_err() && !REFUSED.swap(true, Ordering::Relaxed) {
        tracing::warn!(code = %shown, frame = call.frame, "a present was refused (logged once)");
    }
    long_frames::dxgi(lf_dxgi);
    let dxgi_end = dxgi_start.map(|_| Instant::now());
    long_frames::present(measured);
    let sl_post = lf_on.then(std::time::Instant::now);
    crate::streamline::fsr::presented(&call.chain, call.frame);
    crate::streamline::present_returned(called);
    crate::streamline::present_ends(call.presenting);
    long_frames::streamline(sl_post);
    if let (Some(start), Some(dxgi), Some(end)) = (wall_start, dxgi_start, dxgi_end) {
        tracing::info!("Submit present worker frame={} dxgi_ns={} around_ns={}", call.frame, (end-dxgi).as_nanos(), ((dxgi-start)+end.elapsed()).as_nanos());
    }
}

fn present_worker() -> &'static PresentWorker {
    PRESENT_WORKER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<PresentCall>();
        let spawned = std::thread::Builder::new().name("victory-present".into()).spawn(move || {
            crate::cores::place_present("victory-present");
            for call in rx {
                // Counted as done when dropped, so a panic inside the
                // present cannot leave [`present_idle`] waiting for ever.
                let _done = PresentDone;
                present_now(call);
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "the present thread could not be started; presenting in the line");
        }
        PresentWorker {
            line: Mutex::new(tx),
            handed: std::sync::atomic::AtomicU64::new(0),
            done: Mutex::new(0),
            finished: std::sync::Condvar::new(),
        }
    })
}

/// Counts a present handed to the present thread as done when dropped.
struct PresentDone;

impl Drop for PresentDone {
    fn drop(&mut self) {
        if let Some(w) = PRESENT_WORKER.get() {
            *w.done.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            w.finished.notify_all();
        }
    }
}

/// Waits until every present handed to the present thread has returned.
fn present_idle() {
    let Some(w) = PRESENT_WORKER.get() else {
        return;
    };
    let handed = w.handed.load(Ordering::Acquire);
    let mut done = w.done.lock().unwrap_or_else(|e| e.into_inner());
    while *done < handed {
        done = w.finished.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// Hands `call` to the present thread, or presents it here if that thread
/// is not there.
fn present_handed(call: PresentCall) {
    let w = present_worker();
    w.handed.fetch_add(1, Ordering::AcqRel);
    let sent = w.line.lock().unwrap_or_else(|e| e.into_inner()).send(call);
    if let Err(std::sync::mpsc::SendError(call)) = sent {
        present_now(call);
        *w.done.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    }
}

/// The swap chain and whether making or resizing it may be tried now: a
/// desktop can become presentable again, and DXGI calls during an outage
/// are throttled to one a second.
#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}

impl SwapChainRetry {
    /// `Some(result)` when the call may be made now (a failed call waits a
    /// second before the next), `None` while it may not.
    fn attempt<T, E>(
        &mut self,
        now: Instant,
        operation: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        if self.next_attempt.is_some_and(|next| now < next) {
            return None;
        }
        let result = operation();
        self.next_attempt = result.is_err().then(|| now + Duration::from_secs(1));
        Some(result)
    }
}

struct Presenter {
    vfg: vfg::Generator,
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished). Atomic so `VICTORY_PRESENT_OVERLAP=1`
    /// can drop `self.presenter` before taking `self.submitted` to allocate the
    /// copy's flight number.
    ahead: Vec<(HostList, std::sync::Arc<std::sync::atomic::AtomicU64>)>,
    hwnd: HWND,
    meter: Meter,
    composer: Option<crate::compose::Composer>,
    /// The numbers panel (F3), in every build.
    panel: panel::Panel,
    /// What the card does for frame generation, for the first seconds.
    notice: panel::Notice,
    /// Said while frame generation is paused because the game window is not in front.
    focus: panel::Notice,
    /// The window in front that `focus` names (`VICTORY_FOCUS_REAL=1`; `usize::MAX`: none named yet).
    focus_front: usize,
    /// Said while frame generation waits with the game window in front, the focus nudge's tries
    /// used up (`VICTORY_SL_FOCUS_NUDGE`).
    waiting: panel::Notice,
    /// The F1 settings menu.
    menu: menu::Menu,
    /// The swap chain lets a frame be shown at once ([`tearing`]): its flags, kept for
    /// ResizeBuffers, which may not change them.
    tearing: bool,
    /// Presents ask for that; off for the rest of the run once one such present is refused.
    presents_tearing: bool,
    /// A refused present was logged.
    present_refused: bool,
}

impl Presenter {
    /// Post-present bookkeeping (F3 panel, F1 menu tick, FPS meter & caption).
    fn shown(&mut self, frame: u64) {
        self.panel.frame(self.meter.line_due());
        self.menu.frame();
        self.meter.frame(self.hwnd, frame);
    }
}

/// Whether the swap chain lets a frame be shown as soon as it is presented, not at the screen's
/// next refresh (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`; `VICTORY_TEARING=0`: not). Without it a
/// window in front, which Windows then shows without its compositor ("independent flip"), had
/// each frame wait for a refresh with two buffers: frame times rounded up to whole refreshes,
/// about 2 fps fewer than the same window behind another (2026-11-28). On a G-SYNC or FreeSync
/// screen nothing tears; on others a frame may.
fn tearing(factory: &IDXGIFactory2) -> bool {
    if std::env::var("VICTORY_TEARING").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    // v1.9.6's smooth 60 (VICTORY_REFLEX_FPS, the F1 menu's SMOOTH 60): each frame waits for a refresh.
    if std::env::var("VICTORY_REFLEX_FPS").is_ok_and(|v| v.trim().parse::<u32>().is_ok_and(|n| n > 0)) {
        return false;
    }
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else { return false };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized answer for this feature.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// The swap chain's flags for [`tearing`].
fn chain_flags(tearing: bool) -> DXGI_SWAP_CHAIN_FLAG {
    if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Logs how even the frames since the last line were: the median, the 95th
/// and 99th percentile and the longest interval between presents, and how
/// many took over 50 and over 100 ms (a frame rate of 30 with every frame
/// at 33 ms plays smoothly; one with frames of 20 and 80 ms stutters).
fn frame_times_line(intervals: &mut Vec<f32>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| intervals[((intervals.len() - 1) as f32 * q).round() as usize];
    let over = |ms: f32| intervals.iter().filter(|&&t| t > ms).count();
    tracing::info!(
        target: "victory_gpu::frame_times",
        "frame times: {} frames, median {:.1} ms, p95 {:.1}, p99 {:.1}, longest {:.1}; {} over 50 ms, {} over 100 ms",
        intervals.len(),
        at(0.5),
        at(0.95),
        at(0.99),
        intervals[intervals.len() - 1],
        over(50.0),
        over(100.0)
    );
    intervals.clear();
}

struct Meter {
    long_frames: Option<long_frames::Lines>,
    health: long_frames::HealthSummary,
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The last present counted, and the intervals between presents since
    /// the last frame-rate line, in ms: what the average hides (stutter).
    last: std::time::Instant,
    intervals: Vec<f32>,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            long_frames: long_frames::enabled().then(long_frames::Lines::new),
            health: long_frames::HealthSummary::new(),
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            last: now,
            intervals: Vec::with_capacity(512),
            caption: None,
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND, frame: u64) {
        crate::wswatch::start();
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        crate::flicker_diag::on_frame(frame, crate::draw::dropped_now(), crate::pipeline::making());
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let now = std::time::Instant::now();
        let interval = now - self.last;
        crate::frame_trace::meter(now, interval, frame);
        if let Some(lines) = &mut self.long_frames {
            lines.frame(now, interval, hwnd.0 as usize);
        }
        self.intervals.push(interval.as_secs_f32() * 1000.0);
        self.last = now;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        // (`VICTORY_FOCUS_REAL=1`: the game window's focus checked against the foreground, once a
        // second; nothing set, nothing done.)
        crate::front::second();
        self.health.second(&self.intervals);
        frame_times_line(&mut self.intervals);
        let drawn = crate::draw::drawn();
        if crate::cpu_counts::enabled() {
            crate::cpu_counts::FRAMES.add(u64::from(self.frames));
        }
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = long_frames::SUBMISSIONS.drain(&SUBMISSION_US, long_frames::enabled()).map(|us| us as f64 / 1000.0 / frames);
        let preparing = long_frames::PREP.drain(&PREPARING, long_frames::enabled());
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            preparing[i] as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let left_out = crate::pipeline::take_left_out() as f64 / frames;
        crate::flicker_diag::log_interval(frames, dropped, left_out);
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        let [kept, omitted] = quiet::per_frame(frames);
        let batch_line = crate::draw::batch_counts(frames).map_or_else(String::new, |(recorded, kept)| {
            format!("; indirect batch experiment per frame: {recorded:.1} batched clamp passes recorded, {kept:.1} kept across waits")
        });
        tracing::info!(
            quiet_waits_kept_per_frame = kept,
            quiet_waits_omitted_per_frame = omitted,
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22){batch_line}"
        );
        crate::indirect::merge::line(frames);
        upq::line(frames);
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        crate::gpu_ro::line();
        crate::pipeline::scatter::line();
        crate::land_clash::line_if_due();
        crate::queue::behind_line(frames);
        crate::streamline::line(frames);
        card_clock_line(frames, ms);
        two_queues::line(frames);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        card_times::line(frames);
        crate::shadow::back_line(frames);
        submit_split_line(frames);
        scoped_line(frames);
        crate::refresh_split::line(frames);
        crate::texture::alias_line(frames);
        crate::indirect::clamp_ahead_line(frames);
        fresh_open_line(frames);
        batch_memory_line();
        crate::heap_marks::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + wc_left > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \
                     {wc_left:.1} MB declared written in write-combined memory left on the card (VICTORY_WC_NO_BACK)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
            let same = crate::shadow::SAME_REHASHED.load(Ordering::Relaxed);
            if same > 0 {
                tracing::info!(
                    "whole pieces fetched after a submission the same as the CPU's side, queued to be hashed anew on the card, since the start: {same} (VICTORY_COMPARE_SAME_REHASH)"
                );
            }
            let full = CARD_FULL_REHASHED.load(Ordering::Relaxed);
            if full > 0 {
                tracing::info!(
                    "ranges fetched without a compare (its results area full) whose hashes were stored anew, since the start: {full} (VICTORY_COMPARE_FULL_REHASH)"
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [cpu_us, cpu_bytes, cpu_textures] =
                [0, 1, 2].map(|i| crate::texture::DETILED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let [card_textures, card_dispatches, card_bytes, card_us, card_made, card_refused] =
                std::array::from_fn::<f64, 6, _>(|i| crate::gpudetile::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let modes: Vec<String> = crate::texture::BY_MODE
                .iter()
                .enumerate()
                .filter_map(|(mode, bytes)| {
                    let mb = bytes.swap(0, Ordering::Relaxed) as f64 / frames / 1e6;
                    (mb >= 0.05).then(|| format!("{} {mb:.1}", victory_formats::texture::Swizzle(mode as u32).name()))
                })
                .collect();
            if cpu_bytes + card_bytes > 0.0 {
                tracing::info!(
                    "texture detiling per frame: on the PC {:.2} ms for {:.1} MB ({cpu_textures:.1} textures); on the card \
                     (VICTORY_GPU_DETILE={}) {card_textures:.1} textures in {card_dispatches:.0} dispatches, the PC copying \
                     {:.1} MB as laid out in {:.2} ms, {card_made:.1} stagings made for the card, {card_refused:.1} refused; \
                     MB by swizzle mode: {}",
                    cpu_us / 1e3,
                    cpu_bytes / 1e6,
                    std::env::var("VICTORY_GPU_DETILE").unwrap_or_else(|_| "0".into()),
                    card_bytes / 1e6,
                    card_us / 1e3,
                    modes.join(", ")
                );
            }
            let [through, left, filled, short] =
                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
            let [read, waited] =
                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if read + waited > 0.0 {
                tracing::info!(
                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                );
            }
            let [small, grown, gone] = [0, 1, 2].map(|i| crate::resource::SMALL_COUNTS[i].load(Ordering::Relaxed));
            let whole = crate::resource::SMALL_COUNTS_WHOLE.load(Ordering::Relaxed);
            let reused = crate::resource::SMALL_REUSED.load(Ordering::Relaxed);
            if small + whole + reused > 0 {
                let waiting = crate::resource::small_waiting();
                tracing::info!("VICTORY_SMALL_WHEN_FULL total small={small} grown={grown} gone={gone} waiting={waiting} small_whole={whole} reused={reused}");
            }
            let hits = crate::resource::UPLOAD_RETRIES.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_TEX_RETRY_AFTER_OOM allocation retries total={hits}");
            }
            let bytes = crate::texture::DETILE_TRIMMED.load(Ordering::Relaxed);
            if bytes != 0 {
                tracing::info!("VICTORY_DETILE_TRIM_ON_PRESSURE spare bytes released total={bytes}");
            }
            let hits = REQUESTED_SWEEPS.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_TEX_SWEEP_ON_FULL requested sweeps total={hits}");
            }
            let hits = crate::texture::MIXED_GAPS.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_TEX_MIXED_GAPS gap probes total={hits}");
            }
            let hits = crate::descriptor::host::PARTIAL_FORGOTTEN.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_TEX_PARTIAL_FORGET invalidated fingerprints total={hits}");
            }
            let hits = DETILE_ONLY_LISTS.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_DETILE_ONLY_LISTS detile-only preludes total={hits}");
            }
            let hits = crate::resource::COPY_LAYOUT_HITS.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_TEX_COPY_OFFSETS affected layout operations total={hits}");
            }
            let hits = crate::descriptor::host::PINNED_UPLOADS.load(Ordering::Relaxed);
            if hits != 0 {
                tracing::info!("VICTORY_UPLOAD_IDENTITY pinned flips total={hits}");
            }
            let [early, bytes, changed, deferred] =
                [0, 1, 2, 3].map(|i| crate::texture::PARTIAL_SEEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if early + deferred > 0.0 {
                tracing::info!(
                    "partly mapped textures read again after a write the guards saw, per frame (VICTORY_PARTIAL_WRITTEN=1): \
                     {early:.1} reads the 30-frame rule would have skipped, {:.1} MB, {changed:.1} of them changed (uploaded), \
                     {deferred:.1} writes left for the next frame",
                    bytes / 1e6
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            if crate::cpu_counts::enabled() {
                crate::cpu_counts::report();
            }
            self.logged = std::time::Instant::now();
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::texture::hoist::line();
            if crate::texture::upload_guard() {
                tracing::info!(
                    "stale texture uploads guarded (VICTORY_UPLOAD_GUARD=1), since the start: {} found, {} skipped",
                    crate::texture::UPLOADS_OVER_WRITES[0].load(Ordering::Relaxed),
                    crate::texture::UPLOADS_OVER_WRITES[1].load(Ordering::Relaxed)
                );
            }
            if crate::resource::placed_copied() {
                let left_out = crate::resource::TWIN_COPIES_LEFT_OUT.load(Ordering::Relaxed);
                if left_out > 0 {
                    tracing::info!(
                        "placed copies over host-written textures (VICTORY_PLACED_COPIED=1): {left_out} twin copies left out (level not held)"
                    );
                }
            }
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest, again] =
                    [0, 1, 2, 3, 4, 5].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest not uploaded yet written \
                     {oldest} frames ago), {away} waiting for their memory, {partly} uploaded in part, {again} uploaded whole and \
                     waiting to be looked at again; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
                if crate::descriptor::host::gone_neutral_on() {
                    tracing::info!(
                        "slots given up as streamed out (VICTORY_GONE_NEUTRAL=1), since the start: {} noted, {} of them put \
                         first in the queue when their memory came back",
                        crate::descriptor::host::GONE_NEUTRAL[0].load(Ordering::Relaxed),
                        crate::descriptor::host::GONE_NEUTRAL[1].load(Ordering::Relaxed)
                    );
                }
                if crate::resource::partly_clamp() {
                    tracing::info!(
                        "partly mapped placed textures clamped (VICTORY_PARTLY_CLAMP=1), since the start: {} clamped to first \
                         whole level, {} expanded after upload",
                        crate::draw::PARTLY_CLAMPED[0].load(Ordering::Relaxed),
                        crate::draw::PARTLY_CLAMPED[1].load(Ordering::Relaxed)
                    );
                }
                if crate::descriptor::host::neutral_all_kinds() {
                    let stood = crate::descriptor::host::NEUTRAL_KINDS
                        .each_ref()
                        .map(|n| n.load(Ordering::Relaxed));
                    tracing::info!(
                        "texture slots shown a gray stand-in (VICTORY_NEUTRAL_ALL_KINDS=1), since the start: 2D {} 1D {} 3D {} cube {}",
                        stood[0],
                        stood[1],
                        stood[2],
                        stood[3]
                    );
                }
                // What the queue's room test (`crate::resource::room`) weighs.
                let memory = host().and_then(|h| h.video_memory());
                if let Some([budget, used, _, _]) = memory {
                    long_frames::note_vram_mb(used >> 20, budget >> 20);
                }
                crate::resource::log_keep_free(memory);
                if let Some([budget, used, blocks, buffers, targets, line, effective, filled]) =
                    crate::resource::room_terms(memory)
                {
                    let weighed = used.saturating_sub(blocks) + buffers + targets;
                    tracing::info!(
                        "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                         card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                         {line} MB ({:.1} % of a budget of {budget} MB; {effective} MB after face headroom, {filled} MB in texture \
                         copies): {}",
                        line as f64 * 100.0 / budget.max(1) as f64,
                        if weighed < effective { "room" } else { "no room, new textures wait" }
                    );
                }
                tracing::info!("{}", spare_count_text(&SPARE_COUNT));
                let first_full = crate::draw::HEAP_TEXTURES_FIRST_FULL.swap(0, Ordering::Relaxed);
                let [allow, explicit, no_memory, allowance_off, filled, whole] =
                    crate::resource::first_upload_reasons();
                tracing::info!(
                    "first host textures admitted just over the room line in the last 5 seconds: {first_full}; \
                     first-upload room decisions: {allow} allowed, {explicit} refused by an explicit byte limit, {no_memory} without memory info, \
                     {allowance_off} with the allowance off, {filled} at the texture-copy ceiling, {whole} at the whole-card budget"
                );
                let [looks, mapped, same, staged, all, made, views] =
                    [0, 1, 2, 3, 4, 5, 6].map(|i| crate::draw::HEAP_TEXTURE_NANOS[i].swap(0, Ordering::Relaxed) / 1_000_000);
                let rest = all.saturating_sub(looks + mapped + same + staged + made + views);
                let parts = crate::draw::HEAP_TEXTURE_REST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let waits = crate::descriptor::LOCK_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let passes = crate::draw::HEAP_TEXTURE_PASSES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let slots = crate::draw::HEAP_TEXTURE_SLOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if all > 0 {
                    tracing::info!(
                        "the pass over textures picked by index, in the last 5 seconds: {all} ms in all, of them {looks} ms looking \
                         again at slots uploaded whole, {mapped} ms asking what of a texture's memory is mapped, {same} ms asking \
                         whether a host copy holds what memory holds, {made} ms making host copies (creation and residency), \
                         {views} ms making the slots' views, {staged} ms staging uploads, {} ms the rest; uploaded since the start: \
                         {} textures, {} MB",
                        all.saturating_sub(looks + mapped + same + staged + made + views),
                        crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                        crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20
                    );
                }
                crate::texture::log_copies_release();
                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if served[0] + served[3] > 0 {
                    tracing::info!(
                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                         {:.1} frames after they were due ({} at most: the pass's own lateness), {} after their memory was \
                         found not there, {:.1} frames after their write ({} at most)",
                        served[0],
                        served[1] as f64 / served[0].max(1) as f64,
                        served[2],
                        served[3],
                        served[4] as f64 / served[3].max(1) as f64,
                        served[5]
                    );
                }
                if all > 0 || parts[7] > 0 {
                    let [queue, records, prints, ahead, shown, whole, checks, before] = parts;
                    let [n_frame, n_early, n_bake, t_frame, t_early, t_bake, at_time, at_bytes] = passes;
                    tracing::info!(
                        "the pass over textures picked by index, its rest in the last 5 seconds: {queue} ms telling the queue \
                         what came of each slot, {records} ms reading the slots' records, {prints} ms fingerprints after uploads \
                         and looks that found the host copy the same, {ahead} ms handing first uploads to the copy queue ahead, \
                         {shown} ms slots shown after their upload, flipped or made at once, {whole} ms asking whether a staged \
                         texture's memory is all there, {checks} ms other checks, {} ms not told apart; waited for locks: the \
                         queue's {} ms by the pass ({} ms by other threads), the views' {} ms by the pass ({} ms by other threads); \
                         {before} ms before the passes' loops (not in the line above); passes: {n_frame} the frame's ({} ms), \
                         {n_early} early ({} ms), {n_bake} before bakes ({} ms), {at_time} stopped at their time, {at_bytes} at their \
                         bytes; slots taken {}: {} looked at again and unchanged, {} memory not there, {} no more of it there, \
                         {} nothing to bring up to date, {} held back for room, {} the same as their host copy, {} uploaded \
                         ahead, {} uploaded in the pass's list, {} read through tables",
                        rest.saturating_sub(queue + records + prints + ahead + shown + whole + checks),
                        waits[0],
                        waits[1],
                        waits[2],
                        waits[3],
                        t_frame / 1_000_000,
                        t_early / 1_000_000,
                        t_bake / 1_000_000,
                        slots[0],
                        slots[1],
                        slots[2],
                        slots[3],
                        slots[4],
                        slots[5],
                        slots[6],
                        slots[7],
                        slots[8],
                        slots[9],
                    );
                }
                let shown = crate::draw::HEAP_TEXTURE_SHOWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let nothing = crate::draw::HEAP_TEXTURE_NOTHING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let ahead_of = crate::draw::HEAP_TEXTURE_BEFORE.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                if all > 0 || parts[7] > 0 {
                    let [made_ns, after_ns, flipped_ns, made, after, flipped] = shown;
                    let [due_by_memory, remade, due_list] = ahead_of;
                    tracing::info!(
                        "the pass over textures picked by index, its parts in the last 5 seconds: slots shown: {} ms made at \
                         once ({made}), {} ms shown after their upload ({after}), {} ms flipped ({flipped}); nothing to bring \
                         up to date: {} views of textures the host writes, {} without a texture, {} the host's own texture, {} of \
                         them made at once; before the loops: {due_by_memory} ms making slots due, {remade} ms views made again \
                         and slots flipped, {due_list} ms taking the slots due, {} ms the rest",
                        made_ns / 1_000_000,
                        after_ns / 1_000_000,
                        flipped_ns / 1_000_000,
                        nothing[0],
                        nothing[1],
                        nothing[2],
                        nothing[3],
                        parts[7].saturating_sub(due_by_memory + remade + due_list),
                    );
                }
                if crate::descriptor::host::show_new_later() {
                    tracing::info!(
                        "slots of textures made while lists sent before them ran, shown once those had run \
                         (VICTORY_SHOW_NEW_LATER=1), since the start: {}",
                        crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
                    );
                }
                if crate::descriptor::host::desc_defer_clear() {
                    let s = crate::descriptor::host::DEFER_CLEAR_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
                    tracing::info!(
                        deferred_null = s[0],
                        deferred_stale = s[1],
                        applied_null = s[2],
                        applied_stale = s[3],
                        superseded = s[4],
                        "deferred live bindless descriptor clears (VICTORY_DESC_DEFER_CLEAR=1), since the start"
                    );
                }
                // The queue's lock by place (`crate::descriptor::queue_site`).
                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                let [taken, waited, held, skipped] = lock;
                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                    let ms = |ns: u64| ns / 1_000_000;
                    tracing::info!(
                        "the texture queue's lock in the last 5 seconds: taken {} times ({} by the pass asking of or telling of a \
                         slot, {} taking the slots due, {} making slots due, {} noting a slot's record, {} by table reads, {} for \
                         stale views, {} else); waited for {} ms ({}, {}, {}, {}, {}, {}, {} ms by the same places); held {} ms \
                         taking the slots due, {} ms making slots due, {} ms for stale views; not taken {} times, as nothing would \
                         have changed ({} noting a slot's record, {} by table reads, {} for stale views); since the start, {} slots \
                         taken out by a table read after the first of their frame (VICTORY_TABLED_REREAD=1), {} records of textures \
                         the host writes left out of the queue (VICTORY_QUEUE_HOST_TEXTURES=0)",
                        taken.iter().sum::<u64>(),
                        taken[0],
                        taken[1],
                        taken[2],
                        taken[3],
                        taken[4],
                        taken[5],
                        taken[6],
                        ms(waited.iter().sum::<u64>()),
                        ms(waited[0]),
                        ms(waited[1]),
                        ms(waited[2]),
                        ms(waited[3]),
                        ms(waited[4]),
                        ms(waited[5]),
                        ms(waited[6]),
                        ms(held[1]),
                        ms(held[2]),
                        ms(held[5]),
                        skipped.iter().sum::<u64>(),
                        skipped[3],
                        skipped[4],
                        skipped[5],
                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                    );
                }
            }
            // What went as superseded (`VICTORY_TEXTURE_SUPERSEDED=1`).
            // Port of CodeFloe PR #329 (`02e7d72` / Darner `5c0f390`, infamous20x, GPL-3.0-or-later).
            if let Some(line) = crate::resource::superseded_line() {
                tracing::info!("{line}");
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
                crate::shadow::mirror_line();
                crate::card_owner::line(frames);
            }
            {
                let [n, bytes, unsized_n, unsized_bytes, reach, card_bytes, covered] = crate::shadow::window_census();
                long_frames::note_unsized_windows(unsized_n, unsized_bytes >> 20);
                tracing::info!(
                    "windows of title memory outside buffers: {n} alive {} MB over {} MB of title memory (each byte \
                     once; the rest is held twice), of them {unsized_n} asked for without a length (root views: \
                     vertex blocks) {} MB, each reading {} KiB past its 4 MiB cell (VICTORY_WINDOW_REACH_KB); \
                     windows' sides in the card's memory {} MB",
                    bytes >> 20,
                    covered >> 20,
                    unsized_bytes >> 20,
                    reach >> 10,
                    card_bytes >> 20
                );
                if crate::shadow::vehicle_stream_safe() {
                    let [cross_cell, extended] = crate::shadow::vehicle_stream_stats();
                    let [evicted_idle, dormant, restored, unmapped] = crate::texture::vehicle_live_stats();
                    tracing::info!(
                        "vehicle stream safety (VICTORY_VEHICLE_STREAM_SAFE=1), since the start: \
                         {cross_cell} streams bounded by a next-cell live texture, {extended} upper-half \
                         geometry streams extended to 4 MiB; LIVE cleanup: {evicted_idle} idle-evicted, \
                         {dormant} placed slot-cleared ({restored} restored on move), {unmapped} unmapped dropped"
                    );
                }
            }
            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
            tracing::info!(
                bake_gated_reads = crate::draw::BAKE_GATED_READS.load(Ordering::Relaxed),
                bake_gate_ms = crate::draw::BAKE_GATE_US.load(Ordering::Relaxed) as f64 / 1000.0,
                packed_rect_fields = crate::primitive::PACKED_RECT_FIELDS.load(Ordering::Relaxed),
                empty_depth_clears = crate::list::EMPTY_DEPTH_CLEARS.load(Ordering::Relaxed),
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect ({left_out:.0} of all these left out on purpose: \
                 ray-tracing passes without the structure builder); heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}; CPU XOR detiles so far: {xor_detiles}",
                xor_detiles = victory_formats::texture::cpu_xor_detiles(),
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            crate::hwrt::report_line(frames);
            let (defrag_dispatches, defrag_groups, defrag_indirect) = crate::draw::defrag_counts();
            if defrag_dispatches > 0 || defrag_indirect > 0 {
                tracing::info!(
                    dispatches = defrag_dispatches,
                    groups = defrag_groups,
                    indirect = defrag_indirect,
                    sites = victory_shader::emit::defrag_meet_sites(),
                    lds_reads = victory_shader::emit::defrag_lds_sites().0,
                    lds_writes = victory_shader::emit::defrag_lds_sites().1,
                    "CS_DefragHeap_ComputeRelocations since start"
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        // With DLSS Frame Generation on from our side, the frames shown last second beside the
        // rendered ones, by its own count: a second it showed none of its own reads "40 fps (shown
        // 40 fps)", not a bare "40 fps"; and why, when that is because the game window is not in
        // front (`crate::streamline::focus_notice`). Otherwise (FSR 3's, or none) as before: with
        // frame generation showing more frames than are rendered, both rates.
        let text = match (crate::streamline::shown_last_second(fps), crate::streamline::shown_per_frame()) {
            (Some(shown), _) => {
                let why: std::borrow::Cow<'static, str> = if crate::streamline::focus_notice() {
                    if crate::front::real() {
                        // (`VICTORY_FOCUS_REAL=1`: the program in front named, by its file name and
                        // its window's class; asked again only when another window is in front.)
                        format!(
                            ": frame generation paused, {} in front: click the game window",
                            crate::front::named(crate::front::foreground())
                        )
                        .into()
                    } else {
                        ": frame generation paused, click the game window".into()
                    }
                } else if crate::streamline::focus_waiting() {
                    // (`VICTORY_SL_FOCUS_NUDGE`: in front, and its tries used up.)
                    ": frame generation is waiting: click the game window".into()
                } else {
                    "".into()
                };
                format!(" | Xiaohu {fps:.0} fps (shown {shown:.0} fps{why}) {ms:.1} ms/frame {draws:.0} draws/frame")
            }
            (None, 1) => format!(" | Xiaohu {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame"),
            (None, per) => format!(" | Xiaohu {fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame", fps * f64::from(per)),
        };
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame, false)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their
    /// states. `video` is the movie class decided at the title's Present; it
    /// travels through composer fallbacks and frame generation unchanged.
    ///
    /// The fallbacks (composer not made, before or after a resize; composite
    /// not recorded) release the `presenter` guard itself before they call
    /// this again with no overlay: the call takes the same mutex on the same
    /// thread, so keeping the guard froze victory-submit for good. Not behind
    /// a switch, since its off path is that freeze.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let planes = overlay.and_then(|(over, over_state)| {
            // SAFETY: a live overlay resource.
            let over_desc = unsafe { over.GetDesc() };
            Some((
                over,
                D3D12_RESOURCE_STATES(over_state as i32),
                crate::compose::view(&desc)?,
                crate::compose::view(&over_desc)?,
            ))
        });
        let exposure_on = crate::compose::exposure_active();
        let single_fmt = (planes.is_none() && exposure_on)
            .then(|| crate::compose::view(&desc))
            .flatten();
        let format = if planes.is_some() {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        // A present handed to the present thread (or published onto `victory-send`
        // under `VICTORY_PRESENT_OVERLAP=1`) has returned before the swap chain
        // is touched again (its back buffer, a resize, or Streamline's next frame).
        crate::frame_trace::mark("present.idle", frame, 0);
        { let _wall = crate::cpu_counts::wall::span("previous present"); present_idle(); }
        sender::wait_before_present();
        crate::frame_trace::mark("present.lock", frame, 0);
        let mut presentation = { let _wall = crate::cpu_counts::wall::span("presenter lock"); self.presenter.lock().unwrap_or_else(|e| e.into_inner()) };
        crate::frame_trace::mark("present.acquired", frame, 0);
        let Presentation { presenter, retry } = &mut *presentation;
        if presenter.is_none() {
            *presenter = match retry.attempt(Instant::now(), || self.presenter(width, height, format))? {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, format = format.0, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        // After the presenter is made: one made again (after an outage)
        // starts out tearing.
        if PRESENT_TEARING_REFUSED.load(Ordering::Relaxed) {
            p.presents_tearing = false;
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                }
            }
        } else if single_fmt.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "single-plane composer not made for VICTORY_EXPOSURE; copying plane directly");
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // VFG copies follow the host submission on the same queue.
            // Retry a resize on the next present while those copies retire.
            if !p.vfg.copies_idle() {
                return None;
            }
            p.vfg = vfg::Generator::default();
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            let resized = retry.attempt(Instant::now(), || {
                // SAFETY: no back buffer is held; every submission was waited for.
                unsafe {
                    p.swap_chain
                        .ResizeBuffers(BUFFERS, width, height, format, chain_flags(p.tearing))
                }
            })?;
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                }
            }
        } else if single_fmt.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "single-plane composer not made after resize for VICTORY_EXPOSURE; copying plane directly");
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| flown.load(Ordering::Acquire) <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0))));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.card_whole(card_times::Kind::Present);
            copy.keep(texture);
            let list = &copy.list;
            let composed = if let Some((over, over_state, base_fmt, over_fmt)) = planes {
                copy.keep(over);
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    list.ResourceBarrier(&pre);
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        [(texture, base_fmt), (over, over_fmt)],
                        &back,
                        (width, height),
                    ) {
                        copy.close();
                        drop(back);
                        // The mutex goes back first: the fallback present locks it again.
                        drop(presentation);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes(texture, state_u32, None, frame, video);
                    }
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            "display output: compositing two planes (overlay active)"
                        );
                    }
                    let mut post = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    list.ResourceBarrier(&post);
                    true
                } else {
                    false
                }
            } else if let Some(base_fmt) = single_fmt
                && let Some(composer) = p.composer.as_mut()
            {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                }
                pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                list.ResourceBarrier(&pre);
                let compose_slot = slot.map_or(0, |i| i + 1);
                if let Err(err) = composer.record_single(
                    self,
                    compose_slot,
                    list,
                    (texture, base_fmt),
                    &back,
                    (width, height),
                    crate::compose::exposure_uses_single(base_fmt),
                ) {
                    tracing::warn!(%err, "could not record single-plane VICTORY_EXPOSURE draw; copying plane directly");
                    let mut revert = Vec::with_capacity(2);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        revert.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    revert.push(transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT));
                    list.ResourceBarrier(&revert);
                    false
                } else {
                    let mut post = Vec::with_capacity(2);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    post.push(transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST));
                    list.ResourceBarrier(&post);
                    true
                }
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&pre);
                list.CopyResource(&back, texture);
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            p.panel.draw(self, copy, &back, (width, height), format);
            // While frame generation is paused because the game window is not in front, that
            // is said in the start's notice's place (`VICTORY_FG_FOCUS_NOTICE=0`: not).
            if crate::streamline::focus_notice() {
                // (`VICTORY_FOCUS_REAL=1`: it names the program in front, named again only when
                // another window has come in front, at most twice a second.)
                if crate::front::real() {
                    let front = crate::front::foreground();
                    if front != p.focus_front && p.focus.renamable() {
                        p.focus_front = front;
                        p.focus.name_front(&crate::front::named(front));
                    }
                }
                p.focus.draw(self, copy, &back, (width, height), format);
            } else if crate::streamline::focus_waiting() {
                // (`VICTORY_SL_FOCUS_NUDGE`: in front, and its tries used up.)
                p.waiting.draw(self, copy, &back, (width, height), format);
            } else {
                p.notice.draw(self, copy, &back, (width, height), format);
            }
            p.menu.draw(self, copy, &back, (width, height), format);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if composed {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            } else {
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                post.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                list.ResourceBarrier(&post);
            }
            let lf_on = long_frames::enabled();
            // FSR 3 frame generation: this frame's prepare dispatch, last in
            // the list before the Present (its own descriptor heaps). `video`
            // is the class decided at this title present, not one sampled
            // again here or by the async present worker.
            let lf_fsr = lf_on.then(std::time::Instant::now);
            crate::streamline::fsr::before_present(
                &self.device,
                &p.swap_chain,
                copy,
                [width, height],
                format,
                (texture, state_u32),
                composed && overlay.is_some(),
                video,
            );
            long_frames::streamline(lf_fsr);
            // On a thread of its own ([`present_thread`]), or inline with
            // `VICTORY_DLSSG_TAG_NOW=1`: the frame's tags now (`ONLY_VALID_NOW`),
            // their copies last in this list (every transition of it is undone
            // by here).
            let dlss_fg = crate::streamline::framegen_kind() == Some("DLSS");
            let threaded = present_thread() && dlss_fg;
            let tag_now = !threaded && crate::streamline::tag_now() && dlss_fg;
            let lf_tag = (lf_on && (threaded || tag_now)).then(std::time::Instant::now);
            let presenting_early = (threaded || tag_now).then(|| {
                crate::streamline::present_begins(
                    frame,
                    crate::streamline::Planes {
                        base: (texture, state_u32),
                        overlay: overlay.filter(|_| composed),
                        size: [width, height],
                        format: format.0 as u32,
                    },
                    video,
                    Some(list),
                )
            });
            long_frames::streamline(lf_tag);
            copy.close();
            // Opt-in `VICTORY_PRESENT_OVERLAP=1`: publish Present (and its
            // plain closed copy command list, skipping `wait_sent` and
            // `Host::submit` overhead) onto `victory-send` in strict FIFO order
            // behind this frame's submissions and ahead of next-frame CPU prep.
            // Strictly OFF when unset (`sender::present_overlap() == false`).
            let overlap = !threaded
                && !read_now
                && slot.is_some()
                && !vfg::active()
                && !crate::streamline::fsr::live_swap_chain()
                && sender::present_overlap();
            if overlap && let Some(slot_idx) = slot {
                let copy_cmd = if copy.is_plain_present_copy() {
                    copy.list.cast::<ID3D12CommandList>().ok()
                } else {
                    None
                };
                if let Some(copy_cmd) = copy_cmd {
                    let presenting = if let Some(presenting) = presenting_early {
                        presenting
                    } else {
                        crate::streamline::present_begins_deferred(
                            frame,
                            crate::streamline::Planes {
                                base: (texture, state_u32),
                                overlay: overlay.filter(|_| composed),
                                size: [width, height],
                                format: format.0 as u32,
                            },
                            video,
                        )
                    };
                    let slot_flown = p.ahead[slot_idx].1.clone();
                    slot_flown.store(u64::MAX, Ordering::Release);
                    let chain = p.swap_chain.clone();
                    let tearing = p.presents_tearing;
                    let keep_planes = (texture.clone(), overlay.filter(|_| composed).map(|(o, _)| o.clone()));
                    #[cfg(feature = "diagnostics")]
                    let _ = capture;
                    #[cfg(feature = "diagnostics")]
                    crate::replay::record::present(texture, state);
                    let showing = crate::timeline::span("the host's Present (overlapped)");
                    drop(back);
                    drop(presentation);
                    late_threads();
                    let ticket = crate::queue::show_queued();
                    let number = {
                        let mut submitted = {
                            let _wall = crate::cpu_counts::wall::span("submit lock");
                            self.submitted.lock().unwrap_or_else(|e| e.into_inner())
                        };
                        let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
                        *submitted += 1;
                        let fence = *submitted;
                        slot_flown.store(number, Ordering::Release);
                        {
                            let mut line = line();
                            if crate::cpu_counts::enabled() {
                                line.target_frame = crate::cpu_counts::wall::latest();
                            }
                            line.lists += 1;
                            line.target = fence;
                            line.line.push(Late::Run(Flight {
                                number,
                                fence,
                                lists: Vec::new(),
                                order: Vec::new(),
                                card: None,
                                back: Vec::new(),
                                own: None,
                                _hoist_lists: Vec::new(),
                                texture_back_ranges: Vec::new(),
                                deferred_back_ranges: Vec::new(),
                            }));
                            line.publish_busy();
                        }
                        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
                        sender::publish_show(Box::new(sender::Showing {
                            copy: Some((copy_cmd, fence)),
                            chain,
                            tearing,
                            frame,
                            presenting,
                            _planes: keep_planes,
                            ticket,
                        }));
                        LINE_MOVED.notify_one();
                        RELAY_MOVED.notify_one();
                        number
                    };
                    #[cfg(feature = "diagnostics")]
                    if let Some(taken) = watched {
                        crate::popwatch::sent(taken, number, frame);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = number;
                    showing.end();
                    #[cfg(feature = "diagnostics")]
                    return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                    #[cfg(not(feature = "diagnostics"))]
                    return Some(false);
                }
                // Fallback when `copy` carries deferred work or `card_times`:
                // execute `copy` through `execute_own`, then still publish `Show`.
                let flown = self.execute_own(copy);
                p.ahead[slot_idx].1.store(flown, Ordering::Release);
                #[cfg(feature = "diagnostics")]
                if let Some(taken) = watched {
                    crate::popwatch::sent(taken, flown, frame);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = flown;
                #[cfg(feature = "diagnostics")]
                if let Some((buffer, footprint)) = capture {
                    crate::capture::save_read_back(frame, &buffer, &footprint);
                }
                #[cfg(feature = "diagnostics")]
                crate::replay::record::present(texture, state);
                let presenting = if let Some(presenting) = presenting_early {
                    presenting
                } else {
                    crate::streamline::present_begins_deferred(
                        frame,
                        crate::streamline::Planes {
                            base: (texture, state_u32),
                            overlay: overlay.filter(|_| composed),
                            size: [width, height],
                            format: format.0 as u32,
                        },
                        video,
                    )
                };
                let chain = p.swap_chain.clone();
                let tearing = p.presents_tearing;
                let keep_planes = (texture.clone(), overlay.filter(|_| composed).map(|(o, _)| o.clone()));
                let showing = crate::timeline::span("the host's Present (overlapped)");
                drop(back);
                drop(presentation);
                let ticket = crate::queue::show_queued();
                {
                    let _submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
                    sender::publish_show(Box::new(sender::Showing {
                        copy: None,
                        chain,
                        tearing,
                        frame,
                        presenting,
                        _planes: keep_planes,
                        ticket,
                    }));
                }
                showing.end();
                #[cfg(feature = "diagnostics")]
                return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                #[cfg(not(feature = "diagnostics"))]
                return Some(false);
            }
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1.store(flown, Ordering::Release);
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            if threaded && let Some(presenting) = presenting_early {
                drop(back);
                present_handed(PresentCall {
                    chain: p.swap_chain.clone(),
                    tearing: p.presents_tearing,
                    frame,
                    presenting,
                });
                showing.next("the frame meter");
                p.shown(frame);
                showing.end();
                #[cfg(feature = "diagnostics")]
                return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                #[cfg(not(feature = "diagnostics"))]
                return Some(false);
            }
            // Frame generation: the frame's markers, constants and tags.
            let sl_pre = lf_on.then(std::time::Instant::now);
            let presenting = if let Some(presenting) = presenting_early {
                crate::streamline::present_start(&presenting);
                presenting
            } else {
                crate::streamline::present_begins(
                    frame,
                    crate::streamline::Planes {
                        base: (texture, state_u32),
                        overlay: overlay.filter(|_| composed),
                        size: [width, height],
                        format: format.0 as u32,
                    },
                    video,
                    None,
                )
            };
            let measured = lf_on.then(std::time::Instant::now);
            let called = crate::streamline::present_called(&presenting);
            crate::frame_trace::mark("dxgi.begin", frame, 0);
            let interpolated = p.vfg.prepare(self, &p.swap_chain, &back);
            long_frames::streamline(sl_pre);
            let lf_dxgi = lf_on.then(std::time::Instant::now);
            let shown = {
                let _wall = crate::cpu_counts::wall::span("DXGI");
                if interpolated > 0 {
                    p.swap_chain.Present(1, DXGI_PRESENT(0))
                } else {
                    p.swap_chain.Present(0, if p.presents_tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) })
                }
            };
            crate::frame_trace::mark("dxgi.end", frame, 0);
            if shown.is_err() && p.presents_tearing {
                // A white window on an RTX 5070 at 1440p (2026-11-28): presents that may tear
                // were not shown. The rest of the run presents at the next refresh.
                tracing::warn!(code = %shown, frame, "a present shown at once was refused; presenting at the next refresh for the rest of the run");
                p.presents_tearing = false;
                crate::frame_trace::mark("dxgi.retry.begin", frame, 0);
                let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
                crate::frame_trace::mark("dxgi.retry.end", frame, 0);
            } else if shown.is_err() && !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %shown, frame, "a present was refused (logged once)");
            }
            long_frames::dxgi(lf_dxgi);
            long_frames::present(measured);
            let sl_post = lf_on.then(std::time::Instant::now);
            crate::streamline::fsr::presented(&p.swap_chain, frame);
            crate::streamline::present_returned(called);
            crate::streamline::present_ends(presenting);
            long_frames::streamline(sl_post);
            showing.next("the frame meter");
            p.shown(frame);
            showing.end();
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Lets the swap chain and what presents with it go, once everything
    /// sent has run (`victory upscaler-check`: before Streamline is shut
    /// down; nothing presents afterwards).
    pub(crate) fn drop_presenter(&self) {
        present_idle();
        sender::wait_before_present();
        sender::wait_all_sent_for_teardown();
        settle_now(WHY_SYNC);
        crate::streamline::fsr::drop_swap_chain();
        *self.presenter.lock().unwrap_or_else(|e| e.into_inner()) = Presentation::default();
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing = tearing(&factory);
            tracing::info!(tearing, "swap chain: frames shown as soon as presented (VICTORY_TEARING=0: at the next refresh)");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: chain_flags(tearing).0 as u32,
                ..Default::default()
            };
            // FSR 3 / FSR 4 frame generation (where DLSS Frame Generation does not
            // run): FidelityFX's frame interpolation swap chain. When DLSS
            // Super Resolution is also active (`VICTORY_FSR_SL_PRESENT`, default
            // on), wrap it with Streamline's DXGI swap-chain proxy so
            // `sl.common.dll::presentCommon()` observes presents, frees retired
            // DLSS resources, and tracks VRAM budget (FidelityFX still
            // configures its own inner swap chain via `fsr::Live.swap_chain`).
            let fsr = crate::streamline::fsr::swap_chain(&factory, &self.device, &self.queue, hwnd, &desc)
                .map(crate::streamline::present_hooked_fsr);
            // With frame generation, through Streamline's factory proxy and
            // on its queue proxy: the swap chain is its proxy.
            let proxied = if fsr.is_some() { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let swap_chain = if let Some(swap_chain) = fsr { swap_chain } else { match proxied {
                Some(Ok(swap_chain)) => {
                    crate::streamline::swap_chain_made(true, None);
                    // Frame generation must be off across a change between
                    // windowed and full screen (Streamline's guide, 12.0):
                    // the system's own Alt+Enter is not taken for this window.
                    if let Ok(parent) = swap_chain.GetParent::<IDXGIFactory1>() {
                        let _ = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                    }
                    swap_chain
                }
                Some(Err(e)) => {
                    crate::streamline::swap_chain_made(false, Some(&e));
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?
                }
                // (`VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame
                // generation: Streamline's proxy of it, for its present hook.)
                None => crate::streamline::present_hooked(
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?,
                ),
            } };
            // (`VICTORY_SL_FOCUS_NUDGE`: the window that gets its activation.)
            crate::streamline::swap_chain_window(hwnd.0 as usize);
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                vfg: vfg::Generator::default(),
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                composer: None,
                panel: panel::Panel::new(),
                notice: panel::Notice::new(),
                // (`VICTORY_FOCUS_REAL=1`: with two lines more that name the program in front.)
                focus: if crate::front::real() { panel::Notice::focus_naming() } else { panel::Notice::focus() },
                focus_front: usize::MAX,
                waiting: panel::Notice::waiting(),
                menu: menu::Menu::new(),
                tearing,
                presents_tearing: tearing,
                present_refused: false,
            })
        }
    }
}

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A visible top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    hwnd: usize,
    /// Carries [`TITLE_HOOK`]: a window the title made.
    hooked: bool,
    /// Its client area is not empty.
    sized: bool,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the
/// one our hook marked, else the first with a client area. Pure, for testing.
fn pick_title_window(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .find(|c| c.hooked)
        .or_else(|| candidates.iter().find(|c| c.sized))
        .map(|c| c.hwnd)
}

/// A visible top-level window of this process: the one the title made, if
/// it made one. Not simply the first visible one: started under a
/// pseudoconsole (from Windows Terminal, or by a process that has one), this
/// process also owns a visible `PseudoConsoleWindow` of 0x0 pixels. When
/// that one was above the title's window in z-order, the swap chain was made
/// for it, and the title's window stayed white with no frame ever shown.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                let mut area = RECT::default();
                let sized = GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top;
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate { hwnd: hwnd.0 as usize, hooked, sized });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|hwnd| HWND(hwnd as *mut _))
}

#[cfg(test)]
mod title_window_tests;

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    /// How long between sweeps made behind flights ([`late_free_present`]).
    /// Each settles everything in the air first, and that frame took 36 to
    /// 82 ms instead of ~31 on an RTX 5070 Ti: at every 1.5 s, the 0.7
    /// frames a second over 50 ms that made the prison stutter; without
    /// sweeps, none. So while memory is not pressed they come every
    /// `VICTORY_SWEEP_EVERY_MS` (15,000 by default; 1,500 as before), and
    /// every 1.5 s while it is: the PC's memory under the residency
    /// thresholds ([`crate::residency::pressured`]) or the card's use (less
    /// the texture pool's free part) at the line textures are made up to
    /// ([`crate::resource::room_line`]): textures are held back for room
    /// then, and the sweep is what lets idle ones go (at 97% of the budget
    /// instead, ~150,000 slots were held back a 5 s line for a minute of the
    /// cutscene). Looked at twice a second.
    fn sweep_every_ms(&self) -> u64 {
        const PRESSED_MS: u64 = 1500;
        static EVERY: OnceLock<u64> = OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("VICTORY_SWEEP_EVERY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(15_000)
        });
        if every <= PRESSED_MS {
            return every;
        }
        static LOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        let now = now_ms();
        if now >= LOOKED.load(Ordering::Relaxed) + 500 {
            LOOKED.store(now, Ordering::Relaxed);
            crate::residency::refresh();
            // The card past the line textures are made up to: textures are
            // held back for room, and it is the sweep that lets idle ones go.
            // Asked as the texture pass asks it (`crate::resource::room`,
            // with what is kept for render targets and buffer copies): by
            // the card's use alone it said "not pressed" for seconds at a
            // time while every pass held new textures back (a cutscene:
            // thousands of slots a second held, served up to 32 s after
            // their write, sweeps every 15 s meanwhile).
            // `VICTORY_SWEEP_PRESS_BY_ROOM=0`: by the use alone, as before.
            static BY_ROOM: OnceLock<bool> = OnceLock::new();
            let by_room = *BY_ROOM.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PRESS_BY_ROOM").is_none_or(|v| v != "0"));
            let memory = self.video_memory();
            let card = if by_room {
                !crate::resource::room(memory)
            } else {
                memory.is_none_or(|[budget, used, ..]| {
                    used.saturating_sub(crate::pool::texture_room()) >= crate::resource::room_line(budget)
                })
            };
            let pressed = crate::residency::pressured() || card;
            if PRESSED.swap(pressed, Ordering::Relaxed) != pressed {
                tracing::info!(pressed, every_ms = if pressed { PRESSED_MS } else { every }, "sweeps behind flights");
            }
        }
        if PRESSED.load(Ordering::Relaxed) { PRESSED_MS } else { every }
    }

    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        // (`VICTORY_VRAM_BUDGET_MB`: no more than that is taken as the budget)
        let budget = vram_budget_cap().map_or(own.Budget, |cap| own.Budget.min(cap));
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::shared()
        {
            return Some(made);
        }
        self.shared_buffer_now(size)
    }

    /// [`Host::shared_buffer`], made now.
    pub(crate) fn shared_buffer_now(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Shared, size) {
            return Some(cut);
        }
        self.shared_buffer_own(size)
    }

    /// [`Host::shared_buffer_now`] as an allocation of its own.
    pub(crate) fn shared_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    hot(&self.device, b);
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                buffer_not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| buffer_resident(&self.device, b))).and_then(|()| buffer_mapped(&self.device));
        if made.is_ok()
            && let Some(b) = &buffer
        {
            hot(&self.device, b);
        }
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }

    /// Permanent 256-byte zeroed device-local buffer for zero-padding tail
    /// bytes of reused `placed_cbv` slots (`VICTORY_RESIDENT_FAST=1`).
    pub(crate) fn zero_pad_256(&self) -> Option<&ID3D12Resource> {
        self.zero_pad_256
            .get_or_init(|| {
                let buf = self.uav_buffer(256)?;
                name(&buf, || "placed constants zero pad".into());
                Some(buf)
            })
            .as_ref()
    }

    /// Creates up to `count` device-local UAV buffers of `size` bytes with a
    /// single batched [`buffer_resident_batch`] and a single [`buffer_mapped`]
    /// wait (`VICTORY_RESIDENT_FAST=1`, used by `ahead.rs`).
    pub(crate) fn uav_buffers_batch(&self, size: u64, count: usize) -> Vec<ID3D12Resource> {
        if count == 0 {
            return Vec::new();
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let flags = buffer_not_resident();
        let mut buffers = Vec::with_capacity(count);
        let mut pageables = Vec::with_capacity(count);
        for _ in 0..count {
            MADE[4].fetch_add(1, Ordering::Relaxed);
            MADE[5].fetch_add(size, Ordering::Relaxed);
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a device-local buffer.
            let created = unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
            };
            let Ok(()) = created else { break };
            let Some(b) = buffer else { break };
            #[cfg(feature = "diagnostics")]
            crate::book::made(&b, || "an unordered access buffer".into());
            if let Ok(p) = b.cast::<ID3D12Pageable>() {
                pageables.push(p);
                buffers.push(b);
            }
        }
        if buffers.is_empty() {
            return Vec::new();
        }
        let ready = buffer_resident_batch(&self.device, &pageables)
            .and_then(|()| buffer_mapped(&self.device));
        match ready {
            Ok(()) => {
                for b in &buffers {
                    hot(&self.device, b);
                }
                buffers
            }
            Err(e) => {
                tracing::warn!(error = %e, size, count = buffers.len(), "no batched unordered-access buffers");
                Vec::new()
            }
        }
    }

    /// Creates a dual-sided `(shared_own, uav_card)` pair of `size` bytes with
    /// ONE `MakeResident(2)` and ONE [`buffer_mapped`] wait instead of two of
    /// each (`VICTORY_RESIDENT_FAST=1`).
    pub(crate) fn shared_and_uav_own(&self, size: u64) -> Option<((ID3D12Resource, *mut u8), ID3D12Resource)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let shared_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let card_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let flags = buffer_not_resident();
        let mut shared: Option<ID3D12Resource> = None;
        let mut card: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of two committed buffers.
        let made = unsafe {
            (|| -> windows::core::Result<()> {
                self.device.CreateCommittedResource(&shared_heap, flags, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut shared)?;
                self.device.CreateCommittedResource(&card_heap, flags, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)?;
                let s = shared.as_ref().ok_or_else(windows::core::Error::empty)?;
                let c = card.as_ref().ok_or_else(windows::core::Error::empty)?;
                let pair = [s.cast::<ID3D12Pageable>()?, c.cast::<ID3D12Pageable>()?];
                buffer_resident_batch(&self.device, &pair)?;
                buffer_mapped(&self.device)?;
                hot(&self.device, c);
                s.Map(0, None, Some(&mut data))
            })()
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok() {
            if let Some(s) = &shared {
                crate::book::made(s, || "a shared buffer".into());
            }
            if let Some(c) = &card {
                crate::book::made(c, || "an unordered access buffer".into());
            }
        }
        match made {
            Ok(()) => Some(((shared?, data.cast()), card?)),
            Err(e) => {
                tracing::warn!(error = %e, size, "no paired shared+card buffers");
                None
            }
        }
    }

    /// Creates a dual-sided `(shared_own, shared_own)` pair of `size` bytes
    /// with ONE `MakeResident(2)` and ONE [`buffer_mapped`] wait
    /// (`VICTORY_RESIDENT_FAST=1`, used when `windows_own` falls back to L0).
    pub(crate) fn shared_and_shared_own(&self, size: u64) -> Option<((ID3D12Resource, *mut u8), ID3D12Resource)> {
        MADE[2].fetch_add(2, Ordering::Relaxed);
        MADE[3].fetch_add(size.saturating_mul(2), Ordering::Relaxed);
        let shared_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let flags = buffer_not_resident();
        let mut first: Option<ID3D12Resource> = None;
        let mut second: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of two committed buffers.
        let made = unsafe {
            (|| -> windows::core::Result<()> {
                self.device.CreateCommittedResource(&shared_heap, flags, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut first)?;
                self.device.CreateCommittedResource(&shared_heap, flags, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut second)?;
                let a = first.as_ref().ok_or_else(windows::core::Error::empty)?;
                let b = second.as_ref().ok_or_else(windows::core::Error::empty)?;
                let pair = [a.cast::<ID3D12Pageable>()?, b.cast::<ID3D12Pageable>()?];
                buffer_resident_batch(&self.device, &pair)?;
                buffer_mapped(&self.device)?;
                a.Map(0, None, Some(&mut data))
            })()
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok() {
            if let Some(a) = &first {
                crate::book::made(a, || "a shared buffer".into());
            }
            if let Some(b) = &second {
                crate::book::made(b, || "a shared buffer".into());
            }
        }
        match made {
            Ok(()) => Some(((first?, data.cast()), second?)),
            Err(e) => {
                tracing::warn!(error = %e, size, "no paired shared buffers");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        if runs.is_empty() {
            return String::new();
        }
        let mut pipelines = std::collections::BTreeSet::new();
        for r in runs {
            if let Ok(p) = r.pipelines.try_lock() {
                for name in p.iter() {
                    if pipelines.len() >= 8 {
                        break;
                    }
                    pipelines.insert(name.clone());
                }
            }
        }
        if pipelines.is_empty() {
            format!("; last submission: {} lists (frame {})", runs.len(), crate::frame::current())
        } else {
            let joined: Vec<&str> = pipelines.iter().map(String::as_str).collect();
            format!(
                "; last submission: {} lists (frame {}), bound pipelines [{}]",
                runs.len(),
                crate::frame::current(),
                joined.join(", ")
            )
        }
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

struct DefragCounter {
    gpu: ID3D12Resource,
    upload: ID3D12Resource,
    readback: ID3D12Resource,
    va: u64,
    /// The zeroing copy has been recorded on some list.
    armed: bool,
}

static DEFRAG_COUNTER: Mutex<Option<DefragCounter>> = Mutex::new(None);

fn defrag_buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a 16-byte buffer. The caller keeps it.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 16,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// 人脸重定位会合计数的 GPU 缓冲区；第一次绑定前先在当前列表里清零。
/// The face-relocation counter buffer. The first list to bind it copies zeros
/// in before the dispatch, on that same list.
pub(crate) fn bind_defrag_counter(list: &ID3D12GraphicsCommandList) -> Option<u64> {
    let host = host()?;
    let mut slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        let gpu = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        let upload = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        let readback = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        // SAFETY: the upload mapping covers the 16 bytes just created.
        unsafe {
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data, 0, 16);
            upload.Unmap(0, None);
        }
        let va = unsafe { gpu.GetGPUVirtualAddress() };
        *slot = Some(DefragCounter { gpu, upload, readback, va, armed: false });
    }
    let counter = slot.as_mut()?;
    if !counter.armed {
        // SAFETY: the list is open and records this before the dispatch that adds.
        unsafe {
            list.CopyBufferRegion(&counter.gpu, 0, &counter.upload, 0, 16);
            list.ResourceBarrier(&[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        counter.armed = true;
    }
    Some(counter.va)
}

/// Reads the face-relocation counters after the queue has finished what it
/// already submitted, and logs them with the host's dispatch counts.
pub fn log_defrag_counters() {
    let (dispatches, groups, indirect) = crate::draw::defrag_counts();
    let sites = victory_shader::emit::defrag_meet_sites();
    let (lds_reads, lds_writes) = victory_shader::emit::defrag_lds_sites();
    let Some(host) = host() else {
        tracing::info!(
            dispatches,
            groups,
            indirect,
            sites,
            lds_reads,
            lds_writes,
            "CS_DefragHeap_ComputeRelocations counters, no device to read the waits"
        );
        return;
    };
    let read = host.read_defrag_counters();
    let (meetings, polls, atomics) = read.unwrap_or((0, 0, 0));
    let per_group = if groups == 0 { 0.0 } else { meetings as f64 / groups as f64 };
    let per_meet = if meetings == 0 { 0.0 } else { polls as f64 / meetings as f64 };
    tracing::info!(
        dispatches,
        groups,
        indirect,
        sites,
        lds_reads,
        lds_writes,
        meetings,
        wait_iterations = polls,
        wait_atomics = atomics,
        meetings_per_group = format!("{per_group:.2}"),
        iterations_per_meeting = format!("{per_meet:.2}"),
        "CS_DefragHeap_ComputeRelocations counters"
    );
}

impl Host {
    fn read_defrag_counters(&self) -> Option<(u64, u64, u64)> {
        let slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
        let counter = slot.as_ref()?;
        if !counter.armed {
            return Some((0, 0, 0));
        }
        // SAFETY: objects this process owns. The fence waits for the copy.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            list.ResourceBarrier(&[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&counter.readback, 0, &counter.gpu, 0, 16);
            list.Close().ok()?;
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = windows::core::Owned::new(CreateEventW(None, false, false, None).ok()?);
            self.queue.ExecuteCommandLists(&[Some(list.cast().ok()?)]);
            self.queue.Signal(&fence, 1).ok()?;
            if !fence_reached(fence.GetCompletedValue(), 1) {
                wait_or_poll_host_fence(&fence, 1, *event, "reading defrag counters");
            }
            let mut data = std::ptr::null_mut();
            counter.readback.Map(0, None, Some(&mut data)).ok()?;
            let words = std::slice::from_raw_parts(data as *const u32, 4);
            let out = (u64::from(words[0]), u64::from(words[1]), u64::from(words[2]));
            counter.readback.Unmap(0, None);
            Some(out)
        }
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Every translated shader indexes the descriptor heaps directly (Shader
/// Model 6.6). Windows 10's own Direct3D 12 refuses those root signature
/// flags ("Unsupported bit-flag set (root signature flags c00)"): no pipeline
/// could be made, and the title failed a few seconds later with nothing said
/// of why (RTX 2080 Ti and RTX 2070 reports, Windows 10, 2026-11-27). Said
/// plainly here, and the process ends.
fn require_direct_heaps(device: &ID3D12Device) {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature query writes the structure of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
    };
    let model_ok = asked.is_ok() && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let root_ok = root_with_direct_heaps(device);
    if model_ok && root_ok {
        return;
    }
    let text = format!(
        "Error: this PC's Direct3D 12 cannot run the translated shaders: they need Shader Model 6.6 with directly indexed descriptor heaps (highest shader model here {:#x}; such a root signature was {}). Windows 10's built-in Direct3D 12 does not have it, Windows 11 does; a current graphics driver is needed too. On Windows 10, double-click Get-D3D12.cmd in the build's folder to get Microsoft's newer Direct3D 12 runtime (about 22 MB), then start again.",
        model.HighestShaderModel.0,
        if root_ok { "made" } else { "refused" }
    );
    tracing::error!("{text}");
    println!("{text}");
    std::process::exit(3);
}

fn root_with_direct_heaps(device: &ID3D12Device) -> bool {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description lives through the calls; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).is_err() {
            return false;
        }
        let Some(blob) = blob else { return false };
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).is_ok()
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("Xiaohu"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail;

#[cfg(test)]
mod spare;

#[cfg(test)]
mod refresh_tests;

#[cfg(test)]
mod batch;   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file

#[cfg(test)]
mod cpu_hitch_relay_tests;

#[cfg(test)]
mod submit_hotpath_v2_tests;

#[cfg(test)]
mod mapped_batch_tests {
    use super::MappedBatch;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    #[test]
    fn mapped_batch_coalesces_concurrent_waiters_and_preserves_happens_before() {
        let batch: Arc<MappedBatch<u32>> = Arc::new(MappedBatch::new());
        let flushes = Arc::new(AtomicUsize::new(0));
        let work_done = Arc::new(AtomicUsize::new(0));
        let seen_at_flush = Arc::new(Mutex::new(Vec::<usize>::new()));

        // Hold flush 1 open until all 7 followers have entered `batch.run`.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let flush1_started = Arc::new(Barrier::new(2));

        let b1 = batch.clone();
        let f1 = flushes.clone();
        let w1 = work_done.clone();
        let s1 = seen_at_flush.clone();
        let g1 = gate.clone();
        let st1 = flush1_started.clone();
        let t1 = std::thread::spawn(move || {
            w1.fetch_add(1, Ordering::Release);
            b1.run(|| {
                let n = f1.fetch_add(1, Ordering::AcqRel) + 1;
                s1.lock().unwrap().push(w1.load(Ordering::Acquire));
                if n == 1 {
                    st1.wait();
                    let (lk, cv) = &*g1;
                    let mut open = lk.lock().unwrap();
                    while !*open {
                        open = cv.wait(open).unwrap();
                    }
                }
                Ok(())
            })
        });

        // Wait until flush 1 is actively running.
        flush1_started.wait();

        // Spawn 7 followers while flush 1 is in progress.
        let mut followers = Vec::new();
        for _ in 0..7 {
            let b = batch.clone();
            let f = flushes.clone();
            let w = work_done.clone();
            let s = seen_at_flush.clone();
            followers.push(std::thread::spawn(move || {
                w.fetch_add(1, Ordering::Release);
                b.run(|| {
                    f.fetch_add(1, Ordering::AcqRel);
                    s.lock().unwrap().push(w.load(Ordering::Acquire));
                    Ok(())
                })
            }));
        }

        // Wait until all 7 followers have registered their tickets in `batch.state`.
        loop {
            if batch.state.lock().unwrap().asked == 8 {
                break;
            }
            std::thread::yield_now();
        }

        // Release flush 1; all 7 followers must coalesce into a single flush 2.
        {
            let (lk, cv) = &*gate;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }

        assert_eq!(t1.join().unwrap(), Ok(true));
        let mut leader_count = 0usize;
        let mut coalesced_count = 0usize;
        for h in followers {
            match h.join().unwrap() {
                Ok(true) => leader_count += 1,
                Ok(false) => coalesced_count += 1,
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(flushes.load(Ordering::Acquire), 2, "7 waiters must collapse into 1 follow-up flush");
        assert_eq!(leader_count, 1);
        assert_eq!(coalesced_count, 6);
        let seen = seen_at_flush.lock().unwrap();
        assert_eq!(seen.len(), 2);
        // Flush 2 started strictly after all 8 callers finished their pre-entry work.
        assert_eq!(seen[1], 8);
    }

    #[test]
    fn mapped_batch_propagates_error_to_wave_and_recovers_on_next_call() {
        let batch: Arc<MappedBatch<u32>> = Arc::new(MappedBatch::new());
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let started = Arc::new(Barrier::new(2));

        let b1 = batch.clone();
        let g1 = gate.clone();
        let s1 = started.clone();
        let t1 = std::thread::spawn(move || {
            b1.run(|| {
                s1.wait();
                let (lk, cv) = &*g1;
                let mut open = lk.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
                Ok(())
            })
        });
        started.wait();

        let b2 = batch.clone();
        let t2 = std::thread::spawn(move || b2.run(|| Err(42u32)));
        let b3 = batch.clone();
        let t3 = std::thread::spawn(move || b3.run(|| Err(42u32)));
        loop {
            if batch.state.lock().unwrap().asked == 3 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let (lk, cv) = &*gate;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }
        assert_eq!(t1.join().unwrap(), Ok(true));
        assert_eq!(t2.join().unwrap(), Err(42));
        assert_eq!(t3.join().unwrap(), Err(42));

        // Next call recovers cleanly.
        assert_eq!(batch.run(|| Ok(())), Ok(true));
    }

    #[test]
    fn mapped_batch_recovers_if_leader_panics() {
        let batch: Arc<MappedBatch<u32>> = Arc::new(MappedBatch::new());
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let started = Arc::new(Barrier::new(2));

        let b1 = batch.clone();
        let g1 = gate.clone();
        let s1 = started.clone();
        let t1 = std::thread::spawn(move || {
            b1.run(|| {
                s1.wait();
                let (lk, cv) = &*g1;
                let mut open = lk.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
                panic!("simulated leader panic");
            })
        });
        started.wait();

        let b2 = batch.clone();
        let t2 = std::thread::spawn(move || b2.run(|| Ok(())));
        loop {
            if batch.state.lock().unwrap().asked == 2 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let (lk, cv) = &*gate;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }
        assert!(t1.join().is_err());
        assert_eq!(t2.join().unwrap(), Ok(true));
    }

    #[test]
    fn residency_unlock_unset_parity_bypasses_batch() {
        use super::{mapped_dispatch, residency_unlock_from};
        use std::ffi::OsStr;

        assert!(!residency_unlock_from(None));
        assert!(!residency_unlock_from(Some(OsStr::new(""))));
        assert!(!residency_unlock_from(Some(OsStr::new("0"))));
        assert!(residency_unlock_from(Some(OsStr::new("1"))));

        let batch: MappedBatch<u32> = MappedBatch::new();
        let calls = AtomicUsize::new(0);
        assert_eq!(
            mapped_dispatch(false, &batch, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }),
            Ok(true)
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // Unset path never touches MappedBatch state at all.
        assert_eq!(batch.state.lock().unwrap().asked, 0);
        assert_eq!(batch.state.lock().unwrap().done, 0);
    }

    #[test]
    fn rt_off_v2_spare_floor_override() {
        use super::{SPARE_MOST, parse_spare_floor, spare_pressure_floor_for, spare_pressure_floor_with_override};

        assert_eq!(parse_spare_floor(None), None);
        assert_eq!(parse_spare_floor(Some("")), None);
        assert_eq!(parse_spare_floor(Some("0")), None);
        assert_eq!(parse_spare_floor(Some("off")), None);
        assert_eq!(parse_spare_floor(Some("1")), Some(16 << 20));
        assert_eq!(parse_spare_floor(Some("on")), Some(16 << 20));
        assert_eq!(parse_spare_floor(Some("24")), Some(24 << 20));
        assert_eq!(parse_spare_floor(Some("200")), Some(64 << 20));

        // Unset override preserves exact b049d9fb3 behavior (RT-OFF under 8 GiB -> 0).
        assert_eq!(spare_pressure_floor_for(4 << 30, false, None), 0);
        assert_eq!(spare_pressure_floor_with_override(4 << 30, false, None, None), 0);
        assert_eq!(spare_pressure_floor_with_override(9 << 30, false, None, None), SPARE_MOST);

        // With VICTORY_SPARE_FLOOR=1 (16 MiB), RT-OFF keeps 16 MiB down to 1 GiB free, then drops to 0.
        assert_eq!(spare_pressure_floor_with_override(4 << 30, false, None, Some(16 << 20)), 16 << 20);
        assert_eq!(spare_pressure_floor_with_override(1 << 30, false, None, Some(16 << 20)), 16 << 20);
        assert_eq!(spare_pressure_floor_with_override(512 << 20, false, None, Some(16 << 20)), 0);
    }

    #[test]
    fn ram_tex_deep_resident_fast_unset_default_and_hot_floors() {
        use super::{
            SCRATCH_FAST_FLOOR, SPARE_MOST, UPLOAD_FAST_FLOOR, resident_fast_from, spare_trim_limit,
        };
        use std::ffi::OsStr;

        assert!(!resident_fast_from(None));
        assert!(!resident_fast_from(Some(OsStr::new(""))));
        assert!(!resident_fast_from(Some(OsStr::new("0"))));
        assert!(resident_fast_from(Some(OsStr::new("1"))));

        // Unset (fast=false): exact baseline (SPARE_MOST with 8 GiB free, else 0).
        assert_eq!(spare_trim_limit(true, false, false, SCRATCH_FAST_FLOOR), SPARE_MOST);
        assert_eq!(spare_trim_limit(false, false, false, SCRATCH_FAST_FLOOR), 0);
        assert_eq!(spare_trim_limit(false, false, true, SCRATCH_FAST_FLOOR), 0);

        // VICTORY_RESIDENT_FAST=1: hot floors under normal pressure, 0 on critical commit.
        assert_eq!(spare_trim_limit(false, true, false, SCRATCH_FAST_FLOOR), SCRATCH_FAST_FLOOR);
        assert_eq!(spare_trim_limit(false, true, false, UPLOAD_FAST_FLOOR), UPLOAD_FAST_FLOOR);
        assert_eq!(spare_trim_limit(false, true, true, SCRATCH_FAST_FLOOR), 0);
        assert_eq!(spare_trim_limit(false, true, true, UPLOAD_FAST_FLOOR), 0);
        assert_eq!(spare_trim_limit(true, true, false, SCRATCH_FAST_FLOOR), SPARE_MOST);
    }

    #[test]
    fn allocator_refresh_pacing_and_limited_spare_trim_prevent_bursts() {
        use super::{ALLOCATOR_REFRESH_PACE_MS, Spare, try_claim_refresh_slot};
        use std::sync::atomic::AtomicU64;

        let next = AtomicU64::new(0);
        // First expired allocator claims the slot; peers within pace window defer cleanly.
        assert!(try_claim_refresh_slot(&next, 15_000, ALLOCATOR_REFRESH_PACE_MS));
        assert!(!try_claim_refresh_slot(&next, 15_000, ALLOCATOR_REFRESH_PACE_MS));
        assert!(!try_claim_refresh_slot(&next, 15_149, ALLOCATOR_REFRESH_PACE_MS));
        assert!(try_claim_refresh_slot(&next, 15_150, ALLOCATOR_REFRESH_PACE_MS));
        assert!(!try_claim_refresh_slot(&next, 15_299, ALLOCATOR_REFRESH_PACE_MS));
        assert!(try_claim_refresh_slot(&next, 15_300, ALLOCATOR_REFRESH_PACE_MS));

        // Spare::trim_limited respects both warm floor and per-call item cap.
        let mut spare: Spare<u32> = Spare::new();
        for i in 0..10u32 {
            assert!(spare.give(i, 10 << 20, 200 << 20).is_none());
        }
        // First window establishes `low = 100 MiB` (takes nothing yet).
        assert!(spare.trim_limited(64 << 20, 4).is_empty());
        // Second window: 36 MiB sits above the 64 MiB floor -> takes at most 3 chunks (30 MiB) capped by 2.
        let gone = spare.trim_limited(64 << 20, 2);
        assert_eq!(gone.len(), 2);
        assert_eq!(spare.bytes, 80 << 20);
        // Next window takes 1 more (10 MiB -> 70 MiB, remaining 6 MiB < 10 MiB chunk size).
        let gone2 = spare.trim_limited(64 << 20, 4);
        assert_eq!(gone2.len(), 1);
        assert_eq!(spare.bytes, 70 << 20);
    }

    #[test]
    fn ram_tex_deep_resident_batch_coalesces_and_isolates_errors() {
        use super::ResidentBatch;
        use std::collections::HashSet;

        let batch: Arc<ResidentBatch<u64, &'static str>> = Arc::new(ResidentBatch::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let max_wave = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(HashSet::<u64>::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let started = Arc::new(Barrier::new(2));

        let b0 = batch.clone();
        let c0 = calls.clone();
        let m0 = max_wave.clone();
        let s0 = seen.clone();
        let g0 = gate.clone();
        let st0 = started.clone();
        let t0 = std::thread::spawn(move || {
            b0.run(vec![100], |items| {
                let n = c0.fetch_add(1, Ordering::AcqRel) + 1;
                m0.fetch_max(items.len(), Ordering::Relaxed);
                s0.lock().unwrap().extend(items.iter().copied());
                if n == 1 {
                    st0.wait();
                    let (lk, cv) = &*g0;
                    let mut open = lk.lock().unwrap();
                    while !*open {
                        open = cv.wait(open).unwrap();
                    }
                }
                Ok(())
            })
        });

        started.wait();

        // Launch 7 concurrent callers while wave 1 is blocked.
        let mut followers = Vec::new();
        for id in 1u64..=7 {
            let b = batch.clone();
            let c = calls.clone();
            let m = max_wave.clone();
            let s = seen.clone();
            followers.push(std::thread::spawn(move || {
                b.run(vec![id], |items| {
                    c.fetch_add(1, Ordering::AcqRel);
                    m.fetch_max(items.len(), Ordering::Relaxed);
                    s.lock().unwrap().extend(items.iter().copied());
                    Ok(())
                })
            }));
        }

        // Wait until all 7 followers have enqueued in `pending`.
        loop {
            if batch.state.lock().unwrap().pending.len() == 7 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let (lk, cv) = &*gate;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }

        assert!(t0.join().unwrap().is_ok());
        for f in followers {
            assert!(f.join().unwrap().is_ok());
        }
        // Wave 1 had 1 item, wave 2 coalesced all 7 followers into 1 call!
        assert_eq!(calls.load(Ordering::Acquire), 2);
        assert_eq!(max_wave.load(Ordering::Acquire), 7);
        let seen = seen.lock().unwrap();
        assert!(seen.contains(&100));
        for id in 1u64..=7 {
            assert!(seen.contains(&id), "missing item {id}");
        }

        // Error isolation: 1 failing item (999) in a contended wave must not fail healthy peers.
        let err_batch: Arc<ResidentBatch<u64, &'static str>> = Arc::new(ResidentBatch::new());
        let gate2 = Arc::new((Mutex::new(false), Condvar::new()));
        let started2 = Arc::new(Barrier::new(2));
        let eb0 = err_batch.clone();
        let g2 = gate2.clone();
        let st2 = started2.clone();
        let blocker = std::thread::spawn(move || {
            eb0.run(vec![0], |_| {
                st2.wait();
                let (lk, cv) = &*g2;
                let mut open = lk.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
                Ok(())
            })
        });
        started2.wait();

        let mut handles = Vec::new();
        for id in [1u64, 2, 999, 3, 4] {
            let eb = err_batch.clone();
            handles.push((
                id,
                std::thread::spawn(move || {
                    eb.run(vec![id], |items| {
                        if items.contains(&999) {
                            Err("oom")
                        } else {
                            Ok(())
                        }
                    })
                }),
            ));
        }
        loop {
            if err_batch.state.lock().unwrap().pending.len() == 5 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let (lk, cv) = &*gate2;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }
        assert!(blocker.join().unwrap().is_ok());
        for (id, h) in handles {
            let res = h.join().unwrap();
            if id == 999 {
                assert_eq!(res, Err("oom"));
            } else {
                assert!(res.is_ok(), "healthy peer {id} must not be poisoned by failing item");
            }
        }
    }
    #[test]
    fn vram_tight_enables_indirect_pool_high_residency_and_batch_trim() {
        use super::{indirect_pool_from, residency_priority_from, trim_batch_spares_vec};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_MAXIMUM,
        };

        // Unset parity: exact rel/v2.2-tester defaults.
        assert!(!indirect_pool_from(None, false));
        assert!(indirect_pool_from(Some("1"), false));
        assert!(indirect_pool_from(None, true));
        assert!(!indirect_pool_from(Some("0"), true));

        assert_eq!(residency_priority_from(None, false), None);
        assert_eq!(residency_priority_from(Some("1"), false), Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM));
        assert_eq!(residency_priority_from(Some("high"), false), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
        assert_eq!(residency_priority_from(None, true), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
        assert_eq!(residency_priority_from(Some("1"), true), Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM));
        assert_eq!(residency_priority_from(Some("0"), true), None);

        let mut spares: Vec<u32> = (0..120).collect();
        let excess = trim_batch_spares_vec(&mut spares, 64);
        assert_eq!(spares.len(), 64);
        assert_eq!(excess.len(), 56);
        assert!(trim_batch_spares_vec(&mut spares, 64).is_empty());
    }

    /// Top-level `r7/v23-ram-stack` invariant test: every opt-in switch across
    /// all 4 composed pillars defaults OFF when unset (`rel/v2.2-tester` exact
    /// parity), `reclaim_for_commit` executes cleanly with zero lock inversion,
    /// and `Deferred::default()` composes `placed_cbv` + `transient_staging`.
    #[test]
    fn ram_stack_all_switches_opt_in_off_and_compose_cleanly() {
        assert!(!super::resident_fast(), "VICTORY_RESIDENT_FAST must default off");
        assert!(!crate::pipeline::cache_diet(), "VICTORY_CACHE_DIET must default off");
        assert!(!crate::texture::tex_copies_release(), "VICTORY_TEX_COPIES_RELEASE must default off");
        assert!(!crate::resource::superseded_on(), "VICTORY_TEXTURE_SUPERSEDED must default off");
        assert!(!crate::shadow::no_mirror(), "VICTORY_NO_MIRROR must default off");
        assert!(!crate::shadow::no_mirror_active(), "VICTORY_NO_MIRROR must be inactive when unset");
        assert!(!crate::residency::vram_tight(), "VICTORY_VRAM_TIGHT must default off");
        assert!(!super::indirect_pool(), "VICTORY_INDIRECT_POOL must default off");
        assert_eq!(super::residency_priority(), None, "residency priority must default None");

        // OOM commit-reclaim path touches SPARE, send::SPARE, UPLOAD_SPARE, and shadow::POOL
        // in strict leaf-lock order without deadlocking.
        {
            let _serial = crate::shadow::no_mirror_tests::LAZY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _ = super::reclaim_for_commit();
        }

        // `Deferred` cleanly composes `placed_cbv` (RESIDENT_FAST) and `transient_staging` (TEX_COPIES_RELEASE).
        let def = super::Deferred::default();
        assert!(def.placed_cbv.is_none());
        assert!(def.transient_staging.is_empty());

        // Exercise RESIDENT_FAST + VRAM_TIGHT host invariants in the same stack suite.
        ram_tex_deep_resident_fast_unset_default_and_hot_floors();
        ram_tex_deep_resident_batch_coalesces_and_isolates_errors();
        vram_tight_enables_indirect_pool_high_residency_and_batch_trim();
    }
}

#[cfg(test)]
mod cpu_list_refresh_host {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    #[test]
    fn deferred_clear_keep_capacity_equivalence() {
        let mut d = Deferred::default();
        // Reserve oversized capacities to verify cap shrinking (zero memory bloat).
        d.copies.reserve(8_192);
        d.refreshed.reserve(4_096);
        d.bound.reserve(1_024);
        d.filled.reserve(1_024);
        d.textures.reserve(1_024);
        for i in 0..500usize {
            d.bound.insert(i);
            d.refreshed.insert((i, i * 64, 64));
            d.gpu_written.insert((i, i * 64, 64, false));
            d.filled.insert((i, 64), i as u64);
            d.textures.insert(i);
        }
        d.budget_zeroed = true;
        d.indirect_readable = 0xdead_beef;
        // Simulate upload_bytes accounting (matching `hold_upload` + `Drop`).
        let bytes_before = ALIVE[7].load(Ordering::Relaxed);
        ALIVE[7].fetch_add(16_384, Ordering::Relaxed);
        d.upload_bytes = 16_384;

        d.clear_keep_capacity();

        assert!(d.copies.is_empty() && d.copies.capacity() > 0 && d.copies.capacity() <= 4096);
        assert!(d.refreshed.is_empty() && d.refreshed.capacity() > 0 && d.refreshed.capacity() <= 2048);
        assert!(d.bound.is_empty() && d.bound.capacity() > 0 && d.bound.capacity() <= 512);
        assert!(d.gpu_written.is_empty());
        assert!(d.filled.is_empty() && d.filled.capacity() > 0 && d.filled.capacity() <= 512);
        assert!(d.textures.is_empty() && d.textures.capacity() > 0 && d.textures.capacity() <= 512);
        assert!(!d.budget_zeroed);
        assert_eq!(d.indirect_readable, 0);
        assert_eq!(d.upload_bytes, 0);
        assert_eq!(ALIVE[7].load(Ordering::Relaxed), bytes_before, "ALIVE[7] must be restored exactly");
        // Drop must not double-subtract ALIVE[7].
        drop(d);
        assert_eq!(ALIVE[7].load(Ordering::Relaxed), bytes_before, "Drop after clear_keep_capacity must not double-subtract");

        let mut alias = AliasWrites::default();
        alias.written.reserve(1_024);
        alias.seen.reserve(1_024);
        for i in 0..100usize {
            alias.written.insert(i, i as u64);
            alias.seen.insert(i, (i, i as u64));
        }
        alias.clear_keep_capacity();
        assert!(alias.written.is_empty() && alias.written.capacity() > 0 && alias.written.capacity() <= 512);
        assert!(alias.seen.is_empty() && alias.seen.capacity() > 0 && alias.seen.capacity() <= 512);
    }

    #[test]
    fn refresh_fast_end_to_end_equivalence_and_bench() {
        // Verify default switches are strictly OFF when unset.
        if std::env::var_os("VICTORY_LIST_FAST_V2").is_none_or(|v| v != "1") {
            assert!(!crate::shadow::list_fast_v2());
        }
        if std::env::var_os("VICTORY_REFRESH_FAST").is_none_or(|v| v != "1") {
            assert!(!crate::watch::refresh_fast());
        }

        // End-to-end multi-flush refresh benchmark matching HEAVY profile:
        // 20 flushes/frame x 360 spans = 7,200 spans/frame (87% clean, 13% dirty).
        // Compares legacy `wide_each_from(..., chunk=1)` + `RwLock<BTreeMap>` +
        // per-span atomic `FLUSHES[2]` vs `wide_each_fast` + lock-free atomic page
        // epochs + chunk-batched `FLUSHES[2]`, proving real wall-clock speedup
        // (unlike `r5/cpu-submit-deep`'s serial `sift_clean_spans` which regressed).
        const FLUSHES: usize = 20;
        const SPANS_PER_FLUSH: usize = 360;
        const FRAMES: usize = 25;
        const PAGES: usize = 4096;

        let btree = std::sync::Arc::new(std::sync::RwLock::new(std::collections::BTreeMap::<usize, u64>::new()));
        let atomic_written: std::sync::Arc<Vec<std::sync::atomic::AtomicU64>> = std::sync::Arc::new(
            (0..PAGES).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        );
        {
            let mut m = btree.write().unwrap();
            for p in 0..PAGES {
                let ep = if p % 8 == 0 { 205 } else { 100 };
                m.insert(p, ep);
                atomic_written[p].store(ep, Ordering::Relaxed);
            }
        }
        // Build 360 spans (1..3 pages each), each with per-page `copied = 200` (so ~87% clean).
        let mut flush_spans = Vec::with_capacity(SPANS_PER_FLUSH);
        for i in 0..SPANS_PER_FLUSH {
            let first = (i * 11) % (PAGES - 4);
            let len = 1 + (i % 3);
            flush_spans.push((first, first + len, 200u64));
        }
        let flush_spans = std::sync::Arc::new(flush_spans);

        // Warm wide workers before timing.
        crate::shadow::wide_each_fast(256, 0, |lo, hi| {
            std::hint::black_box(lo + hi);
        });

        let clean_old = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let dirty_old = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let t_old = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..FLUSHES {
                let s = std::sync::Arc::clone(&flush_spans);
                let bt = std::sync::Arc::clone(&btree);
                let co = std::sync::Arc::clone(&clean_old);
                let do_ = std::sync::Arc::clone(&dirty_old);
                crate::shadow::wide_each_from(SPANS_PER_FLUSH, 0, 1, move |i| {
                    let (first, last, taken) = s[i];
                    let g = bt.read().unwrap();
                    let is_clean = g.range(first..last).all(|(_, &w)| w <= taken);
                    drop(g);
                    if is_clean {
                        co.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let g = bt.read().unwrap();
                        let mut sum = 0u64;
                        for (&p, &w) in g.range(first..last) {
                            if w > taken {
                                sum = sum.wrapping_add(p as u64 ^ w);
                            }
                        }
                        std::hint::black_box(sum);
                        do_.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        }
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let clean_new = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let dirty_new = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let t_new = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..FLUSHES {
                let s = &flush_spans;
                let aw = &atomic_written;
                let cn = &clean_new;
                let dn = &dirty_new;
                crate::shadow::wide_each_fast(SPANS_PER_FLUSH, 0, |lo, hi| {
                    let mut local_clean = 0u64;
                    let mut local_dirty = 0u64;
                    for &(first, last, taken) in &s[lo..hi] {
                        let mut is_clean = true;
                        for p in first..last {
                            if aw[p].load(Ordering::Acquire) > taken {
                                is_clean = false;
                                break;
                            }
                        }
                        if is_clean {
                            local_clean += 1;
                        } else {
                            let mut sum = 0u64;
                            for p in first..last {
                                let w = aw[p].load(Ordering::Acquire);
                                if w > taken {
                                    sum = sum.wrapping_add(p as u64 ^ w);
                                }
                            }
                            std::hint::black_box(sum);
                            local_dirty += 1;
                        }
                    }
                    if local_clean > 0 {
                        cn.fetch_add(local_clean, Ordering::Relaxed);
                    }
                    if local_dirty > 0 {
                        dn.fetch_add(local_dirty, Ordering::Relaxed);
                    }
                });
            }
        }
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        assert_eq!(clean_old.load(Ordering::Relaxed), clean_new.load(Ordering::Relaxed));
        assert_eq!(dirty_old.load(Ordering::Relaxed), dirty_new.load(Ordering::Relaxed));
        let speedup = old_ms / new_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh host_refresh_front (20x360=7200 spans/f, clean={}/f, dirty={}/f): legacy={old_ms:.3} ms/f, fast={new_ms:.3} ms/f ({speedup:.2}x speedup)",
            clean_new.load(Ordering::Relaxed) / FRAMES as u64,
            dirty_new.load(Ordering::Relaxed) / FRAMES as u64,
        );
        assert!(new_ms < old_ms, "expected parallel refresh_fast ({new_ms:.3} ms/f) < legacy ({old_ms:.3} ms/f)");
    }
}

#[cfg(test)]
mod present_overlap_tests {
    use super::{Flight, Late, covered_by, join_ranges, join_ranges_fast, landable, landable_late};

    fn dummy_flight(number: u64, fence: u64) -> Late {
        Late::Run(Flight {
            number,
            fence,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            _hoist_lists: Vec::new(),
            texture_back_ranges: Vec::new(),
            deferred_back_ranges: Vec::new(),
        })
    }

    #[test]
    fn present_overlap_relay_lock_trims_and_bench() {
        // 1) Differential correctness of `landable_late` vs `landable`.
        let items = vec![
            Late::Signal(0x100, 1),
            dummy_flight(1, 10),
            Late::Signal(0x100, 2),
            dummy_flight(2, 15),
            dummy_flight(3, 15),
            Late::Signal(0x200, 3),
            dummy_flight(4, 22),
            Late::Signal(0x200, 4),
        ];
        let fences: Vec<Option<u64>> = items
            .iter()
            .map(|l| match l {
                Late::Run(f) => Some(f.fence),
                _ => None,
            })
            .collect();
        for completed in 0..=25 {
            assert_eq!(
                landable_late(&items, completed),
                landable(&fences, completed),
                "landable_late mismatch at completed={completed}"
            );
        }

        // 2) Differential correctness of `covered_by` & `join_ranges_fast` vs `join_ranges`.
        let mut base = Vec::<(usize, usize)>::new();
        let mut fast = Vec::<(usize, usize)>::new();
        let waves: &[&[(usize, usize)]] = &[
            &[],
            &[(100, 100), (200, 150)],
            &[(100, 200), (500, 600), (300, 400)],
            &[(120, 180), (300, 400), (510, 590)], // 100% covered
            &[(200, 300)],                          // touches both sides -> merges into (100, 400)
            &[(150, 350), (100, 400)],              // 100% covered after merge
            &[(550, 700), (50, 120)],               // partial overlaps on both ends
            &[(50, 400), (500, 700)],               // exact duplicates
        ];
        for (i, wave) in waves.iter().enumerate() {
            join_ranges(&mut base, wave.iter().copied());
            join_ranges_fast(&mut fast, wave);
            assert_eq!(fast, base, "join_ranges_fast mismatch at wave {i}");
        }
        assert!(covered_by(&fast, 50, 400));
        assert!(covered_by(&fast, 60, 390));
        assert!(covered_by(&fast, 200, 200));
        assert!(!covered_by(&fast, 400, 401));
        assert!(!covered_by(&fast, 350, 520));

        // 3) Release microbenchmark: steady-state recurring declared ranges under LINE lock.
        let mut steady_base: Vec<(usize, usize)> = (0..16).map(|i| (i * 0x10_0000, i * 0x10_0000 + 0x8_0000)).collect();
        let mut steady_fast = steady_base.clone();
        let incoming: Vec<(usize, usize)> = (0..16).map(|i| (i * 0x10_0000 + 0x1000, i * 0x10_0000 + 0x4_0000)).collect();
        const ITERS: usize = 100_000;

        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            join_ranges(&mut steady_base, std::hint::black_box(&incoming).iter().copied());
        }
        let base_ns = t0.elapsed().as_secs_f64() * 1e9 / ITERS as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..ITERS {
            join_ranges_fast(&mut steady_fast, std::hint::black_box(&incoming));
        }
        let fast_ns = t1.elapsed().as_secs_f64() * 1e9 / ITERS as f64;
        assert_eq!(steady_fast, steady_base);
        eprintln!(
            "[bench] LINE written join_ranges (16 recurring spans): baseline={base_ns:.1} ns/op, overlap={fast_ns:.1} ns/op ({:.2}x)",
            base_ns / fast_ns.max(1e-6)
        );
    }
}


#[cfg(test)]
mod watch_ask_fast_host_tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    /// Proves `collapse_refresh_spans` + single-walk merge + incremental own-list
    /// extension produces bit-identical `(Shadow, min_from, max_to)` spans to
    /// baseline double-walk `copy_spans`, and benchmarks HEAVY's per-frame
    /// `finding what to ask` workload (~16 subs/f x 4 lists x mixed Fill/Refresh/GpuWrite).
    #[test]
    fn watch_ask_fast_copy_spans_equivalence_and_bench() {
        const SHADOWS: usize = 64;
        let shadows: Vec<Arc<crate::shadow::Shadow>> = (0..SHADOWS)
            .map(|i| crate::shadow::Shadow::unbacked((0x1000_0000 + i * 0x10_0000) as u64, std::ptr::null_mut(), 0x10_0000, false))
            .collect();

        // Build 16 submissions x 4 lists = 64 lists with ~300 mixed steps each (~19,200 steps/frame:
        // ~7,400 Step::Refresh + ~10,000 Step::Fill + ~1,800 Step::GpuWrite, matching HEAVY).
        let mut lists: Vec<Vec<Step>> = Vec::with_capacity(64);
        let mut collapsed: Vec<Vec<(Arc<crate::shadow::Shadow>, usize, usize)>> = Vec::with_capacity(64);
        for l in 0..64usize {
            let mut steps = Vec::with_capacity(300);
            for k in 0..300usize {
                if k % 3 == 0 {
                    // Repeated refreshes on ~16 shadows per list at varied offsets.
                    let si = (l * 7 + (k / 9)) % SHADOWS;
                    let base = 0x1000_0000 + si * 0x10_0000;
                    let off = (k * 4096) % 0x8_0000;
                    steps.push(Step::Refresh(shadows[si].clone(), base + off, 8192));
                } else if k % 11 == 0 {
                    let si = (l + k) % SHADOWS;
                    let base = 0x1000_0000 + si * 0x10_0000;
                    steps.push(Step::GpuWrite(shadows[si].clone(), base, 4096, false));
                } else {
                    steps.push(Step::Fill(0x2000_0000 + k * 64, 0x3000_0000 + k * 64, 512, None));
                }
            }
            let mut c = Vec::new();
            collapse_refresh_spans(&steps, &mut c);
            lists.push(steps);
            collapsed.push(c);
        }
        // Small `own.list()` from card_steps (2 refreshes).
        let own_steps = vec![
            Step::Refresh(shadows[0].clone(), 0x1000_0000 + 0x9_0000, 4096),
            Step::Refresh(shadows[SHADOWS - 1].clone(), 0x1000_0000 + (SHADOWS - 1) * 0x10_0000 + 0xA_0000, 4096),
        ];
        let mut own_collapsed = Vec::new();
        collapse_refresh_spans(&own_steps, &mut own_collapsed);

        // Verify exact span equivalence on all 16 submissions.
        let mut b_old = Batch::default();
        let mut b_new = Batch::default();
        for s in 0..16 {
            // Legacy double-walk over raw steps (title + own).
            b_old.spans.clear();
            b_old.spans_at.clear();
            let mut last = (0usize, 0usize);
            for steps in std::iter::once(&own_steps).chain(lists[s * 4..(s + 1) * 4].iter()) {
                for step in steps {
                    let Step::Refresh(shadow, addr, len) = step else { continue };
                    let (from, to) = (*addr, *addr + *len);
                    let key = Arc::as_ptr(shadow) as usize;
                    let at = if last.0 == key && key != 0 {
                        last.1
                    } else {
                        match b_old.spans_at.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(p) => {
                                let idx = b_old.spans.len();
                                p.insert(idx);
                                b_old.spans.push((shadow.clone(), from, to));
                                idx
                            }
                        }
                    };
                    last = (key, at);
                    let sp = &mut b_old.spans[at];
                    sp.1 = sp.1.min(from);
                    sp.2 = sp.2.max(to);
                }
            }
            // Fast single-walk over pre-collapsed lists + incremental own extend.
            b_new.spans.clear();
            b_new.spans_at.clear();
            let mut last_n = (0usize, 0usize);
            for c in &collapsed[s * 4..(s + 1) * 4] {
                if b_new.spans.is_empty() {
                    for (shadow, from, to) in c {
                        let key = Arc::as_ptr(shadow) as usize;
                        let idx = b_new.spans.len();
                        b_new.spans_at.insert(key, idx);
                        b_new.spans.push((shadow.clone(), *from, *to));
                        last_n = (key, idx);
                    }
                } else {
                    for (shadow, from, to) in c {
                        let key = Arc::as_ptr(shadow) as usize;
                        let at = if last_n.0 == key && key != 0 {
                            last_n.1
                        } else {
                            match b_new.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                                std::collections::hash_map::Entry::Vacant(p) => {
                                    let idx = b_new.spans.len();
                                    p.insert(idx);
                                    b_new.spans.push((shadow.clone(), *from, *to));
                                    idx
                                }
                            }
                        };
                        last_n = (key, at);
                        let sp = &mut b_new.spans[at];
                        sp.1 = sp.1.min(*from);
                        sp.2 = sp.2.max(*to);
                    }
                }
            }
            for (shadow, from, to) in &own_collapsed {
                let key = Arc::as_ptr(shadow) as usize;
                match b_new.spans_at.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        let sp = &mut b_new.spans[*e.get()];
                        sp.1 = sp.1.min(*from);
                        sp.2 = sp.2.max(*to);
                    }
                    std::collections::hash_map::Entry::Vacant(p) => {
                        let idx = b_new.spans.len();
                        p.insert(idx);
                        b_new.spans.push((shadow.clone(), *from, *to));
                    }
                }
            }
            let mut map_old: std::collections::BTreeMap<usize, (usize, usize)> = b_old
                .spans
                .iter()
                .map(|(sh, f, t)| (Arc::as_ptr(sh) as usize, (*f, *t)))
                .collect();
            let mut map_new: std::collections::BTreeMap<usize, (usize, usize)> = b_new
                .spans
                .iter()
                .map(|(sh, f, t)| (Arc::as_ptr(sh) as usize, (*f, *t)))
                .collect();
            assert_eq!(map_old, map_new, "submission {s}: collapsed spans diverged!");
            map_old.clear();
            map_new.clear();
        }

        // Release microbenchmark: 200 frames of 16 submissions/frame.
        const FRAMES: usize = 200;
        let t_old = Instant::now();
        let mut old_sum = 0usize;
        for _ in 0..FRAMES {
            for s in 0..16 {
                // Walk 1 (title runs) + collect ranges
                b_old.spans.clear();
                b_old.spans_at.clear();
                let mut last = (0usize, 0usize);
                for steps in &lists[s * 4..(s + 1) * 4] {
                    for step in steps {
                        let Step::Refresh(shadow, addr, len) = step else { continue };
                        let (from, to) = (*addr, *addr + *len);
                        let key = Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 { last.1 } else {
                            *b_old.spans_at.entry(key).or_insert_with(|| {
                                let idx = b_old.spans.len();
                                b_old.spans.push((shadow.clone(), from, to));
                                idx
                            })
                        };
                        last = (key, at);
                        let sp = &mut b_old.spans[at];
                        sp.1 = sp.1.min(from);
                        sp.2 = sp.2.max(to);
                    }
                }
                let r1: Vec<(usize, usize)> = b_old.spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)).collect();
                old_sum += r1.len();
                // Walk 2 (own + title runs) + fill_ranges
                b_old.spans.clear();
                b_old.spans_at.clear();
                last = (0, 0);
                for steps in std::iter::once(&own_steps).chain(lists[s * 4..(s + 1) * 4].iter()) {
                    for step in steps {
                        let Step::Refresh(shadow, addr, len) = step else { continue };
                        let (from, to) = (*addr, *addr + *len);
                        let key = Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 { last.1 } else {
                            *b_old.spans_at.entry(key).or_insert_with(|| {
                                let idx = b_old.spans.len();
                                b_old.spans.push((shadow.clone(), from, to));
                                idx
                            })
                        };
                        last = (key, at);
                        let sp = &mut b_old.spans[at];
                        sp.1 = sp.1.min(from);
                        sp.2 = sp.2.max(to);
                    }
                }
                b_old.fill_ranges();
                old_sum += b_old.ranges.len();
            }
        }
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let t_new = Instant::now();
        let mut new_sum = 0usize;
        let mut reused_ranges = Vec::with_capacity(64);
        for _ in 0..FRAMES {
            for s in 0..16 {
                b_new.spans.clear();
                b_new.spans_at.clear();
                let mut last = (0usize, 0usize);
                for c in &collapsed[s * 4..(s + 1) * 4] {
                    if b_new.spans.is_empty() {
                        for (shadow, from, to) in c {
                            let key = Arc::as_ptr(shadow) as usize;
                            let idx = b_new.spans.len();
                            b_new.spans_at.insert(key, idx);
                            b_new.spans.push((shadow.clone(), *from, *to));
                            last = (key, idx);
                        }
                    } else {
                        for (shadow, from, to) in c {
                            let key = Arc::as_ptr(shadow) as usize;
                            let at = if last.0 == key && key != 0 { last.1 } else {
                                *b_new.spans_at.entry(key).or_insert_with(|| {
                                    let idx = b_new.spans.len();
                                    b_new.spans.push((shadow.clone(), *from, *to));
                                    idx
                                })
                            };
                            last = (key, at);
                            let sp = &mut b_new.spans[at];
                            sp.1 = sp.1.min(*from);
                            sp.2 = sp.2.max(*to);
                        }
                    }
                }
                b_new.fill_ranges_into(&mut reused_ranges);
                new_sum += reused_ranges.len();
                // Incremental own extend only (no second walk!)
                b_new.own_ranges.clear();
                for (shadow, from, to) in &own_collapsed {
                    let key = Arc::as_ptr(shadow) as usize;
                    let (at, grew) = match b_new.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => {
                            let idx = *e.get();
                            let sp = &mut b_new.spans[idx];
                            let g = *from < sp.1 || *to > sp.2;
                            if g {
                                sp.1 = sp.1.min(*from);
                                sp.2 = sp.2.max(*to);
                            }
                            (idx, g)
                        }
                        std::collections::hash_map::Entry::Vacant(p) => {
                            let idx = b_new.spans.len();
                            p.insert(idx);
                            b_new.spans.push((shadow.clone(), *from, *to));
                            (idx, true)
                        }
                    };
                    if grew && shadow.asked_ahead() {
                        let sp = &b_new.spans[at];
                        b_new.own_ranges.push((sp.1, sp.2));
                    }
                }
                new_sum += b_new.own_ranges.len();
            }
        }
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        assert!(old_sum > 0 && new_sum > 0);
        eprintln!(
            "BENCH watch_ask_fast finding_spans (16subx4lists/f): old={old_ms:.4} ms/f new={new_ms:.4} ms/f ({:.2}x)",
            old_ms / new_ms.max(1e-9)
        );
    }
}

