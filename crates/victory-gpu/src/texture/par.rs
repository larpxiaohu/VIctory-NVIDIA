//! Parallel per-slot preparation for the bindless texture pass (`VICTORY_TEXPAR`).
//!
//! `State::heap_textures` normally checks, hashes, inspects memory mappings, and
//! stages textures one slot after another on a single thread within a wall-clock
//! cap (`12 ms` early / `32 ms` frame). When `VICTORY_TEXPAR` is enabled (off by
//! default), independent per-slot work runs in bounded waves (`CHUNK = 64`)
//! across `land::each_texpar` worker threads while every queue mutation, VRAM
//! admission check, descriptor publish, and command-list recording stays
//! single-threaded and strictly ordered.
//!
//! Composes with:
//! - `cpu-texthread` (`HEAP_TEXTURES_ASIDE`): neither Phase 1 (`prepare_wave`)
//!   nor Phase 2 (`prepare_staging_batch`) touches `HostList`; only the caller's
//!   ordered Phase 3 touches `HostList`.
//! - `cpu-texhash`: Phase 1 delegates directly to `texture::fingerprint`,
//!   `texture::unchanged_precheck` (-> `texture::unchanged`), and
//!   `texture::title_span`.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::descriptor::View;
use crate::object::This;

/// Slots prepared per parallel wave (matches `Tells::BATCH` so time/byte caps
/// stay tight without speculative overwork on unused tail slots).
pub(crate) const CHUNK: usize = 64;

/// Minimum due slots in a pass before fanning out across workers.
pub(crate) const MIN_SLOTS: usize = 8;

/// Maximum upload stagings batched in parallel per sub-batch within a wave.
pub(crate) const UPLOAD_BATCH: usize = 16;

/// Parses `VICTORY_TEXPAR` given the host's hardware thread count.
/// - Unset, empty, `"0"`, or invalid -> `0` (OFF: exact serial path).
/// - `"1"` -> auto `(available / 4).clamp(2, 4)` (4 on 16-thread CPUs; `0` on 1-thread).
/// - `"2"..="8"` -> explicit thread count (clamped to `2..=8`).
pub(crate) fn parse_threads(raw: Option<&str>, available: usize) -> usize {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let Ok(n) = val.parse::<usize>() else {
        return 0;
    };
    match n {
        0 => 0,
        1 => {
            if available < 2 {
                0
            } else {
                (available / 4).clamp(2, 4)
            }
        }
        other => {
            if available < 2 {
                0
            } else {
                other.clamp(2, 8)
            }
        }
    }
}

/// Scales the multicore worker count (`VICTORY_TEXPAR_MT=1`) from the host's
/// hardware thread count (`available_parallelism`):
/// - Never more than half the hardware threads (`<= available / 2`), keeping
///   headroom for `victory-submit`, `victory-relay`, list workers, and the title.
/// - Never below today's 4-worker floor on 6-core / 12-thread CPUs.
/// - Capped at 8 workers so dual-CCD AMD X3D CPUs (24T/32T) stay inside one
///   8-core X3D CCD (`keep_many_on_fast_cores`).
pub(crate) fn scale_mt_threads(available: usize) -> usize {
    if available < 4 {
        0
    } else {
        ((available * 3) / 8).clamp(2, 8).min(available / 2)
    }
}

/// Parses `VICTORY_TEXPAR_MT` given the host's hardware thread count.
/// - Unset, empty, `"0"`, or invalid -> `0` (OFF).
/// - `"1"` -> [`scale_mt_threads`] (e.g. 4 on 12T, 6 on 16T, 8 on 24T/32T).
/// - `"2"..="12"` -> explicit thread count (clamped to `2..=12`, `0` on 1T).
pub(crate) fn parse_mt_threads(raw: Option<&str>, available: usize) -> usize {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let Ok(n) = val.parse::<usize>() else {
        return 0;
    };
    match n {
        0 => 0,
        1 => scale_mt_threads(available),
        other => {
            if available < 2 {
                0
            } else {
                other.clamp(2, 12)
            }
        }
    }
}

/// Configured multicore thread count from `VICTORY_TEXPAR_MT`; `0` when unset.
pub(crate) fn mt_threads() -> usize {
    static MT_THREADS: OnceLock<usize> = OnceLock::new();
    *MT_THREADS.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        let raw = std::env::var("VICTORY_TEXPAR_MT").ok();
        parse_mt_threads(raw.as_deref(), avail)
    })
}

/// Whether extended multicore texture-pass parallelization (`VICTORY_TEXPAR_MT`)
/// is enabled (parallel `before(1)` flips/remakes, extended Phase 1 view/publish
/// prechecks, parallel `at_once`/`show_later` publish prep, and machine-scaled
/// worker counts).
pub(crate) fn mt_on() -> bool {
    mt_threads() >= 2
}

/// Configured thread count (caller + helpers); `0` means both `VICTORY_TEXPAR`
/// and `VICTORY_TEXPAR_MT` are off.
pub(crate) fn threads() -> usize {
    let mt = mt_threads();
    if mt >= 2 {
        return mt;
    }
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        let raw = std::env::var("VICTORY_TEXPAR").ok();
        parse_threads(raw.as_deref(), avail)
    })
}

/// Whether parallel texture-pass preparation is enabled (`VICTORY_TEXPAR` or
/// `VICTORY_TEXPAR_MT`).
pub(crate) fn on() -> bool {
    threads() >= 2
}

/// Whether a pass with `due_len` slots should use the parallel wave path.
pub(crate) fn enabled_for(due_len: usize) -> bool {
    on() && due_len >= MIN_SLOTS
}

/// Marks a worker thread as inside the texture pass for lock-wait attribution.
pub(crate) struct WorkerInPass(bool);

impl WorkerInPass {
    fn enter() -> Self {
        Self(crate::descriptor::IN_TEXTURE_PASS.replace(true))
    }
}

/// Enters `IN_TEXTURE_PASS` on a worker thread (used by `descriptor::host`
/// parallel flip/remake workers).
pub(crate) fn enter_worker_in_pass() -> WorkerInPass {
    WorkerInPass::enter()
}

impl Drop for WorkerInPass {
    fn drop(&mut self) {
        crate::descriptor::IN_TEXTURE_PASS.set(self.0);
    }
}

/// Partitions `items` into `(unique, dups)` by `index_of`:
/// - `unique` contains every item whose slot index appears exactly once in
///   `items` (strictly disjoint slots, safe to execute concurrently).
/// - `dups` contains all items whose slot index appears two or more times,
///   preserved in their exact original relative order for serial execution.
pub(crate) fn partition_distinct_slots<T>(items: Vec<T>, index_of: impl Fn(&T) -> u32) -> (Vec<T>, Vec<T>) {
    let n = items.len();
    if n < 2 {
        return (items, Vec::new());
    }
    let mut order: Vec<(u32, usize)> = items.iter().enumerate().map(|(pos, item)| (index_of(item), pos)).collect();
    order.sort_unstable_by_key(|&(slot, _)| slot);
    let mut is_dup = vec![false; n];
    let mut any_dup = false;
    for pair in order.windows(2) {
        if pair[0].0 == pair[1].0 {
            is_dup[pair[0].1] = true;
            is_dup[pair[1].1] = true;
            any_dup = true;
        }
    }
    if !any_dup {
        return (items, Vec::new());
    }
    let mut unique = Vec::with_capacity(n);
    let mut dups = Vec::new();
    for (pos, item) in items.into_iter().enumerate() {
        if is_dup[pos] {
            dups.push(item);
        } else {
            unique.push(item);
        }
    }
    (unique, dups)
}

/// Wall-scaled nanosecond breakdown for one parallel Phase 1 wave:
/// `[look, view, map, same, prt]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WaveTimings {
    pub(crate) look: u64,
    pub(crate) view: u64,
    pub(crate) map: u64,
    pub(crate) same: u64,
    pub(crate) prt: u64,
}

impl WaveTimings {
    /// Scales raw per-worker accumulated timings down to the wave's observed
    /// wall duration so `HEAP_TEXTURE_NANOS` / `HEAP_TEXTURE_REST` stay
    /// commensurate with wall-clock pass time (`HEAP_TEXTURE_NANOS[4]`).
    pub(crate) fn scale_to_wall(raw: [u64; 5], wall_ns: u64) -> Self {
        let sum: u128 = raw.iter().map(|&v| u128::from(v)).sum();
        if sum == 0 || wall_ns == 0 {
            return Self::default();
        }
        let wall = u128::from(wall_ns);
        let mut scaled = [0u64; 5];
        let mut assigned = 0u64;
        let mut max_idx = 0usize;
        for i in 0..5 {
            if raw[i] > raw[max_idx] {
                max_idx = i;
            }
            let part = ((u128::from(raw[i]) * wall) / sum) as u64;
            scaled[i] = part;
            assigned += part;
        }
        if let Some(rem) = wall_ns.checked_sub(assigned) {
            scaled[max_idx] = scaled[max_idx].saturating_add(rem);
        }
        Self {
            look: scaled[0],
            view: scaled[1],
            map: scaled[2],
            same: scaled[3],
            prt: scaled[4],
        }
    }
}

/// Precomputed read-only metadata for a placed texture slot.
pub(crate) struct PrePlaced {
    pub(crate) address: u64,
    pub(crate) placed_len: u64,
    pub(crate) mapped: u64,
}

/// Precomputed classification for a `View::Shader` slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreShader {
    SizedMissing,
    SizedBuffer,
    SizedHostFilled,
    SizedTexture(u64),
    UnsizedHostFilled,
    UnsizedOther,
}

/// Read-only Phase 1 preparation output for one slot that was not resolved as
/// `Skip`, `Unchanged`, `Away`, or `NeedSerial`.
pub(crate) struct PreReady {
    pub(crate) recheck_changed: Option<(u64, u64, u8, u64)>,
    pub(crate) held: Option<crate::descriptor::HeldView>,
    pub(crate) held_key: Option<u64>,
    pub(crate) placed: Option<PrePlaced>,
    pub(crate) shader: Option<PreShader>,
    /// `(copy_serial, is_unchanged)` when `unchanged_precheck` ran safely.
    pub(crate) pre_same: Option<(u64, bool)>,
    /// Precomputed `(at, len, fingerprint)` verified against `title_span` / `staged_memory`.
    pub(crate) pre_print: Option<(u64, u64, u64)>,
    /// Extended `VICTORY_TEXPAR_MT` Phase 1 view/publish prechecks (`None` when `mt` is off).
    pub(crate) pre_shows_other: Option<bool>,
    pub(crate) pre_made_from: Option<bool>,
    /// Existing title resource pointer (`usize` for `Send`) when already present in `PLACED_TEXTURES` or `View::Shader`.
    pub(crate) existing_res: Option<usize>,
    /// Existing full-detail (`copy.base == 0`) host texture when already made, avoiding a second lock + `GetDesc()`.
    pub(crate) existing_copy: Option<Arc<crate::resource::HostTexture>>,
    pub(crate) pre_tabled: Option<bool>,
    pub(crate) pre_host_wrote: Option<bool>,
    pub(crate) pre_aliased: Option<bool>,
}

/// Phase 1 outcome for a single slot in a wave.
pub(crate) enum PreOutcome {
    /// `mark == Some(0)` on a non-bake pass: slot already left the queue.
    Skip,
    /// `mark` did not match `write` or `queue_batch` is off: handle serially.
    NeedSerial,
    /// Recheck fingerprint matched: slot is unchanged.
    Unchanged {
        at: u64,
        len: u64,
        print: u64,
        looks: u8,
        uploaded: u64,
    },
    /// Placed texture has zero mapped bytes.
    Away {
        recheck_changed: Option<(u64, u64, u8, u64)>,
        address: u64,
    },
    /// Ready for ordered Phase 2/3 admission, staging, and publish.
    Ready(Box<PreReady>),
    /// Ready payload stored inline inside [`WaveScratch::ready`] at index `.0`
    /// (`VICTORY_DESC_SLOT_FAST=1`, zero `Box` heap allocation per slot).
    ReadyInline(u32),
}

/// Per-slot result of parallel Phase 1.
pub(crate) struct PreSlot {
    pub(crate) outcome: PreOutcome,
}

impl PreSlot {
    /// Fast heuristic: could this slot require an upload in Phase 2/3?
    pub(crate) fn likely_upload(&self) -> bool {
        let PreOutcome::Ready(ready) = &self.outcome else {
            return false;
        };
        Self::ready_likely_upload(ready)
    }

    #[inline]
    fn ready_likely_upload(ready: &PreReady) -> bool {
        if matches!(ready.pre_same, Some((_, true))) {
            return false;
        }
        if matches!(
            ready.shader,
            Some(PreShader::SizedMissing | PreShader::SizedHostFilled | PreShader::UnsizedHostFilled)
        ) {
            return false;
        }
        ready.held.is_some()
    }
}

/// Reusable per-wave Phase 1 storage (`VICTORY_DESC_SLOT_FAST=1`), avoiding
/// per-wave `SyncSlots` / `Vec` allocations and per-slot `Box<PreReady>` allocations.
pub(crate) struct WaveScratch {
    slots: Vec<UnsafeCell<Option<PreSlot>>>,
    ready: Vec<UnsafeCell<Option<PreReady>>>,
    len: usize,
}

impl Default for WaveScratch {
    fn default() -> Self {
        Self {
            slots: Vec::with_capacity(CHUNK),
            ready: Vec::with_capacity(CHUNK),
            len: 0,
        }
    }
}

impl WaveScratch {
    fn reset(&mut self, count: usize) {
        for cell in self.slots.iter_mut().take(self.len) {
            *cell.get_mut() = None;
        }
        for cell in self.ready.iter_mut().take(self.len) {
            *cell.get_mut() = None;
        }
        if self.slots.len() < count {
            self.slots.resize_with(count, || UnsafeCell::new(None));
        }
        if self.ready.len() < count {
            self.ready.resize_with(count, || UnsafeCell::new(None));
        }
        self.len = count;
    }

    pub(crate) fn clear(&mut self) {
        for cell in self.slots.iter_mut().take(self.len) {
            *cell.get_mut() = None;
        }
        for cell in self.ready.iter_mut().take(self.len) {
            *cell.get_mut() = None;
        }
        self.len = 0;
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn likely_upload(&self, i: usize) -> bool {
        // SAFETY: `&self` has exclusive read access after `prepare_wave_fast` finishes.
        let Some(slot) = (unsafe { &*self.slots[i].get() }).as_ref() else {
            return false;
        };
        match &slot.outcome {
            PreOutcome::Ready(ready) => PreSlot::ready_likely_upload(ready),
            PreOutcome::ReadyInline(idx) => {
                // SAFETY: `idx < self.len`, populated during `prepare_wave_fast`.
                (unsafe { &*self.ready[*idx as usize].get() })
                    .as_ref()
                    .is_some_and(PreSlot::ready_likely_upload)
            }
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn ready_ref(&self, i: usize) -> Option<&PreReady> {
        // SAFETY: `&self` has exclusive read access after `prepare_wave_fast` finishes.
        let slot = (unsafe { &*self.slots[i].get() }).as_ref()?;
        match &slot.outcome {
            PreOutcome::Ready(ready) => Some(ready),
            PreOutcome::ReadyInline(idx) => {
                // SAFETY: `idx < self.len`.
                (unsafe { &*self.ready[*idx as usize].get() }).as_ref()
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn take_slot(&mut self, i: usize) -> (PreSlot, Option<PreReady>) {
        let slot = self.slots[i]
            .get_mut()
            .take()
            .unwrap_or(PreSlot { outcome: PreOutcome::Skip });
        if let PreOutcome::ReadyInline(idx) = slot.outcome {
            let ready = self.ready[idx as usize].get_mut().take();
            (PreSlot { outcome: PreOutcome::ReadyInline(idx) }, ready)
        } else {
            (slot, None)
        }
    }
}

struct SyncWaveRefs<'a> {
    slots: &'a [UnsafeCell<Option<PreSlot>>],
    ready: &'a [UnsafeCell<Option<PreReady>>],
}

// SAFETY: Each index `i` is uniquely claimed via `AtomicUsize::fetch_add`, so
// no two workers access the same `slots[i]` or `ready[i]` concurrently.
unsafe impl Sync for SyncWaveRefs<'_> {}

impl SyncWaveRefs<'_> {
    unsafe fn write_inline(&self, i: usize, outcome: PreOutcome, ready: Option<PreReady>) {
        if let Some(r) = ready {
            // SAFETY: exclusive ownership of index `i` guaranteed by caller.
            unsafe {
                *self.ready[i].get() = Some(r);
                *self.slots[i].get() = Some(PreSlot { outcome: PreOutcome::ReadyInline(i as u32) });
            }
        } else {
            // SAFETY: exclusive ownership of index `i` guaranteed by caller.
            unsafe {
                *self.slots[i].get() = Some(PreSlot { outcome });
            }
        }
    }
}

/// Wrapper allowing disjoint per-index writes from `land::each_texpar` workers.
struct SyncSlots<T>(Box<[UnsafeCell<Option<T>>]>);

// SAFETY: Each index `i` is claimed at most once via `AtomicUsize::fetch_add`,
// so no two threads ever access the same `UnsafeCell` slot concurrently.
unsafe impl<T: Send> Sync for SyncSlots<T> {}

impl<T: Send> SyncSlots<T> {
    fn new(len: usize) -> Self {
        let mut vec = Vec::with_capacity(len);
        vec.resize_with(len, || UnsafeCell::new(None));
        Self(vec.into_boxed_slice())
    }

    /// # Safety
    /// Caller must hold exclusive ownership of index `i`.
    unsafe fn write(&self, i: usize, value: T) {
        // SAFETY: exclusive ownership guaranteed by caller.
        unsafe { *self.0[i].get() = Some(value) };
    }

    fn into_vec(self) -> Vec<T> {
        // `land::each_texpar` propagates any worker panic before returning, so
        // every slot is initialized whenever execution reaches here.
        self.0
            .into_vec()
            .into_iter()
            .map(|cell| cell.into_inner().expect("every wave slot initialized"))
            .collect()
    }
}

/// Runs read-only Phase 1 preparation across `threads` workers for a wave of
/// `due.len()` slots (typically `<= CHUNK`). When `mt` is true
/// (`VICTORY_TEXPAR_MT`), also precomputes read-only `shows_other`, `made_from`,
/// `existing_res`, `existing_copy` (when `base == 0`), `pre_tabled`,
/// `pre_host_wrote`, and `pre_aliased` in parallel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_wave(
    due: &[(u32, u64)],
    known: &[Option<(u64, u64, u64, u8, u64)>],
    handles: &[Option<u64>],
    host: &crate::descriptor::host::HostHeap,
    queue_batch: bool,
    sized: bool,
    recheck_on: bool,
    mt: bool,
    threads: usize,
) -> (Vec<PreSlot>, WaveTimings) {
    let count = due.len();
    debug_assert_eq!(count, known.len());
    debug_assert_eq!(count, handles.len());
    if count == 0 {
        return (Vec::new(), WaveTimings::default());
    }
    let wall_start = std::time::Instant::now();
    let slots = SyncSlots::<PreSlot>::new(count);
    let next = AtomicUsize::new(0);
    let raw_ns: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    let workers = threads.min(count).max(1);
    let held_only = crate::resource::held_only();
    let show_after = crate::descriptor::host::show_after();

    crate::land::each_texpar(threads, workers, &|_| {
        let _in_pass = WorkerInPass::enter();
        let mut local = [0u64; 5];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            let (index, write) = due[i];
            let (outcome, ready) = prepare_one_raw(
                index,
                write,
                known[i],
                handles[i],
                host,
                queue_batch,
                sized,
                recheck_on,
                mt,
                false,
                held_only,
                show_after,
                &mut local,
            );
            let slot = match ready {
                Some(r) => PreSlot { outcome: PreOutcome::Ready(Box::new(r)) },
                None => PreSlot { outcome },
            };
            // SAFETY: `i` was uniquely claimed by `next.fetch_add(1)`.
            unsafe { slots.write(i, slot) };
        }
        for (dst, src) in raw_ns.iter().zip(local) {
            if src != 0 {
                dst.fetch_add(src, Ordering::Relaxed);
            }
        }
    });

    let wall_ns = wall_start.elapsed().as_nanos() as u64;
    let raw = [
        raw_ns[0].load(Ordering::Relaxed),
        raw_ns[1].load(Ordering::Relaxed),
        raw_ns[2].load(Ordering::Relaxed),
        raw_ns[3].load(Ordering::Relaxed),
        raw_ns[4].load(Ordering::Relaxed),
    ];
    (slots.into_vec(), WaveTimings::scale_to_wall(raw, wall_ns))
}

/// Zero-alloc Phase 1 wave preparation (`VICTORY_DESC_SLOT_FAST=1`): populates
/// `scratch` in place (zero `Box<PreReady>` and zero `SyncSlots` allocations)
/// and forwards lock-free read-only prechecks even when `VICTORY_TEXPAR_MT` is off.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_wave_fast(
    scratch: &mut WaveScratch,
    due: &[(u32, u64)],
    known: &[Option<(u64, u64, u64, u8, u64)>],
    handles: &[Option<u64>],
    host: &crate::descriptor::host::HostHeap,
    queue_batch: bool,
    sized: bool,
    recheck_on: bool,
    mt: bool,
    threads: usize,
) -> WaveTimings {
    let count = due.len();
    debug_assert_eq!(count, known.len());
    debug_assert_eq!(count, handles.len());
    scratch.reset(count);
    if count == 0 {
        return WaveTimings::default();
    }
    let wall_start = std::time::Instant::now();
    let refs = SyncWaveRefs {
        slots: &scratch.slots[..count],
        ready: &scratch.ready[..count],
    };
    let next = AtomicUsize::new(0);
    let raw_ns: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    let workers = threads.min(count).max(1);
    let held_only = crate::resource::held_only();
    let show_after = crate::descriptor::host::show_after();

    crate::land::each_texpar(threads, workers, &|_| {
        let _in_pass = WorkerInPass::enter();
        let mut local = [0u64; 5];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            let (index, write) = due[i];
            let (outcome, ready) = prepare_one_raw(
                index,
                write,
                known[i],
                handles[i],
                host,
                queue_batch,
                sized,
                recheck_on,
                mt,
                true,
                held_only,
                show_after,
                &mut local,
            );
            // SAFETY: `i` was uniquely claimed by `next.fetch_add(1)`.
            unsafe { refs.write_inline(i, outcome, ready) };
        }
        for (dst, src) in raw_ns.iter().zip(local) {
            if src != 0 {
                dst.fetch_add(src, Ordering::Relaxed);
            }
        }
    });

    let wall_ns = wall_start.elapsed().as_nanos() as u64;
    let raw = [
        raw_ns[0].load(Ordering::Relaxed),
        raw_ns[1].load(Ordering::Relaxed),
        raw_ns[2].load(Ordering::Relaxed),
        raw_ns[3].load(Ordering::Relaxed),
        raw_ns[4].load(Ordering::Relaxed),
    ];
    WaveTimings::scale_to_wall(raw, wall_ns)
}

#[allow(clippy::too_many_arguments)]
fn prepare_one_raw(
    index: u32,
    write: u64,
    knew: Option<(u64, u64, u64, u8, u64)>,
    handle: Option<u64>,
    host: &crate::descriptor::host::HostHeap,
    queue_batch: bool,
    sized: bool,
    recheck_on: bool,
    mt: bool,
    fast_precheck: bool,
    held_only: bool,
    show_after: bool,
    local: &mut [u64; 5],
) -> (PreOutcome, Option<PreReady>) {
    let mark = if queue_batch { host.texture_slot_write(index) } else { None };
    if mark == Some(0) {
        return (PreOutcome::Skip, None);
    }
    let checked = match mark {
        Some(cur) if cur == write => knew,
        _ => return (PreOutcome::NeedSerial, None),
    };
    let mut recheck_changed = None;
    if let Some((at, len, print, looks, uploaded)) = checked {
        let t = std::time::Instant::now();
        let looked = crate::texture::fingerprint(at, len);
        local[0] += t.elapsed().as_nanos() as u64;
        if looked == print {
            return (
                PreOutcome::Unchanged { at, len, print, looks, uploaded },
                None,
            );
        }
        recheck_changed = Some((at, len, looks, uploaded));
    }

    let t_view = std::time::Instant::now();
    let (held, held_key) = handle
        .and_then(|h| host.deferred_texture_source(index, h))
        .map_or((None, None), |(v, k)| (Some(v), k));
    local[1] += t_view.elapsed().as_nanos() as u64;

    let mut placed = None;
    let mut shader = None;
    let mut pre_same = None;
    let mut pre_print = None;
    let mut pre_shows_other = None;
    let mut pre_made_from = None;
    let mut existing_res = None;
    let mut existing_copy = None;
    let mut pre_tabled = None;
    let mut pre_host_wrote = None;
    let mut pre_aliased = None;
    let precheck_meta = mt || fast_precheck;

    if let Some((View::Placed(false, resource_desc, desc), _)) = &held
        && (!sized || resource_desc[0] != 1)
    {
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        let first = crate::resource::first_mip(desc);
        let placed_len = crate::resource::placed_bytes_from(resource_desc, first).unwrap_or(1);
        let t_map = std::time::Instant::now();
        let mapped = crate::texture::mapped_bytes(address as *const u8, placed_len as usize);
        local[2] += t_map.elapsed().as_nanos() as u64;
        if mapped == 0 {
            return (PreOutcome::Away { recheck_changed, address }, None);
        }
        placed = Some(PrePlaced { address, placed_len, mapped });
        let partly = mapped < placed_len;
        if let Some(res) = crate::resource::texture_at_existing(address, resource_desc) {
            let staged = crate::texture::is_staged(res);
            if precheck_meta {
                existing_res = Some(res as usize);
                pre_tabled = Some(staged);
                if let Some(copy) = crate::resource::made_copy(res)
                    && copy.base == 0
                {
                    existing_copy = Some(copy);
                }
                if !staged {
                    pre_host_wrote = Some(crate::texture::host_wrote(res as usize));
                    pre_aliased = Some(crate::resource::is_aliased(res));
                }
            }
            if !staged {
                let need_prt = !partly && recheck_on;
                let t_same = std::time::Instant::now();
                if crate::texture::tex_simd_fast() {
                    if let Some((serial, same, cached_print)) = crate::texture::unchanged_precheck_with_print(
                        res,
                        first,
                        need_prt,
                        recheck_changed.is_some(),
                    ) {
                        pre_same = Some((serial, same));
                        pre_print = cached_print;
                    }
                } else {
                    pre_same = crate::texture::unchanged_precheck(res, first);
                }
                local[3] += t_same.elapsed().as_nanos() as u64;
                if need_prt && pre_print.is_none() {
                    let t_prt = std::time::Instant::now();
                    pre_print = crate::texture::title_span(res, first)
                        .map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)));
                    local[4] += t_prt.elapsed().as_nanos() as u64;
                }
            }
        } else if !partly && recheck_on {
            // Brand-new placed texture: precompute fingerprint for its full span;
            // Phase 3 uses it only when `staged_memory(res) == Some((address, placed_len))`.
            let t_prt = std::time::Instant::now();
            pre_print = Some((address, placed_len, crate::texture::fingerprint(address, placed_len)));
            local[4] += t_prt.elapsed().as_nanos() as u64;
        }
    } else if let Some((view @ View::Shader(object, _), _)) = &held {
        let t_view2 = std::time::Instant::now();
        let (is_title_tex, kind) = if sized {
            match handle.and_then(|h| crate::descriptor::shader_view_snapshot(h, view)) {
                None => (false, PreShader::SizedMissing),
                Some(crate::resource::ShaderViewLooks::Buffer) => (false, PreShader::SizedBuffer),
                Some(crate::resource::ShaderViewLooks::HostFilled) => (false, PreShader::SizedHostFilled),
                Some(crate::resource::ShaderViewLooks::Texture(bytes)) => {
                    (true, PreShader::SizedTexture(bytes.unwrap_or(1)))
                }
            }
        } else if crate::resource::buffer_bytes(*object as This).is_none()
            && !crate::resource::title_fills(*object as This)
        {
            (false, PreShader::UnsizedHostFilled)
        } else {
            let is_tex = crate::resource::buffer_bytes(*object as This).is_none();
            (is_tex, PreShader::UnsizedOther)
        };
        local[1] += t_view2.elapsed().as_nanos() as u64;
        shader = Some(kind);
        if is_title_tex {
            let res = *object as This;
            let staged = crate::texture::is_staged(res);
            if precheck_meta {
                existing_res = Some(res as usize);
                pre_tabled = Some(staged);
                if let Some(copy) = crate::resource::made_copy(res)
                    && copy.base == 0
                {
                    existing_copy = Some(copy);
                }
                if !staged {
                    pre_host_wrote = Some(crate::texture::host_wrote(res as usize));
                    pre_aliased = Some(crate::resource::is_aliased(res));
                }
            }
            if !staged {
                let t_same = std::time::Instant::now();
                if crate::texture::tex_simd_fast() {
                    if let Some((serial, same, cached_print)) = crate::texture::unchanged_precheck_with_print(
                        res,
                        0,
                        recheck_on,
                        recheck_changed.is_some(),
                    ) {
                        pre_same = Some((serial, same));
                        pre_print = cached_print;
                    }
                } else {
                    pre_same = crate::texture::unchanged_precheck(res, 0);
                }
                local[3] += t_same.elapsed().as_nanos() as u64;
                if recheck_on && pre_print.is_none() {
                    let t_prt = std::time::Instant::now();
                    pre_print = crate::texture::title_span(res, 0)
                        .map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)));
                    local[4] += t_prt.elapsed().as_nanos() as u64;
                }
            }
        }
    }

    // Read-only view/publish prechecks: under `VICTORY_TEXPAR_MT`, uses full
    // `texture_slot_made_from`; under `VICTORY_DESC_SLOT_FAST=1`, uses strictly
    // lock-free `texture_slot_shows_other` (lock-free `SHAPES_FAST`) and
    // `texture_slot_made_from_lockfree` (never takes `Made` lock from workers).
    if precheck_meta
        && !matches!(
            shader,
            Some(PreShader::SizedMissing | PreShader::SizedHostFilled | PreShader::UnsizedHostFilled)
        )
    {
        let t_pub = std::time::Instant::now();
        let so = held_only && handle.is_some_and(|h| host.texture_slot_shows_other(index, h));
        pre_shows_other = Some(so);
        if !so && show_after {
            pre_made_from = if mt {
                Some(handle.is_some_and(|h| host.texture_slot_made_from(index, h)))
            } else {
                handle.and_then(|h| host.texture_slot_made_from_lockfree(index, h))
            };
        }
        local[1] += t_pub.elapsed().as_nanos() as u64;
    }

    (
        PreOutcome::Skip,
        Some(PreReady {
            recheck_changed,
            held,
            held_key,
            placed,
            shader,
            pre_same,
            pre_print,
            pre_shows_other,
            pre_made_from,
            existing_res,
            existing_copy,
            pre_tabled,
            pre_host_wrote,
            pre_aliased,
        }),
    )
}

/// Runs `host.mirror(index, handle, true)` in parallel across `threads` workers
/// for a batch of strictly distinct `(index, handle)` `at_once` publish slots
/// (e.g. non-texture `Nothing` or `Same` slots already admitted in order).
/// Returns elapsed wall nanoseconds.
pub(crate) fn parallel_mirror_batch(
    host: &crate::descriptor::host::HostHeap,
    pairs: &[(u32, u64)],
    threads: usize,
) -> u64 {
    let count = pairs.len();
    if count == 0 {
        return 0;
    }
    let started = std::time::Instant::now();
    if count < 2 || threads < 2 {
        for &(index, handle) in pairs {
            let _ = host.mirror(index, handle, true);
        }
        return started.elapsed().as_nanos() as u64;
    }
    let next = AtomicUsize::new(0);
    let workers = threads.min(count).max(1);
    crate::land::each_texpar(threads, workers, &|_| {
        let _in_pass = WorkerInPass::enter();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            let (index, handle) = pairs[i];
            let _ = host.mirror(index, handle, true);
        }
    });
    started.elapsed().as_nanos() as u64
}

/// Runs `host.prepare_show_later(index, handle, upload_key)` (writing neutral
/// descriptors under per-slot `made.lock(index)`) in parallel across `threads`
/// workers for a batch of strictly distinct committed `late` upload slots.
/// Returns `(prepared_flags, wall_ns)`.
pub(crate) fn parallel_show_later_batch(
    host: &crate::descriptor::host::HostHeap,
    items: &[(u32, u64, Option<u64>)],
    threads: usize,
) -> (Vec<bool>, u64) {
    let count = items.len();
    if count == 0 {
        return (Vec::new(), 0);
    }
    let started = std::time::Instant::now();
    if count < 2 || threads < 2 {
        let flags = items
            .iter()
            .map(|&(index, handle, uploaded)| host.prepare_show_later(index, handle, uploaded))
            .collect();
        return (flags, started.elapsed().as_nanos() as u64);
    }
    let out = SyncSlots::<bool>::new(count);
    let next = AtomicUsize::new(0);
    let workers = threads.min(count).max(1);
    crate::land::each_texpar(threads, workers, &|_| {
        let _in_pass = WorkerInPass::enter();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            let (index, handle, uploaded) = items[i];
            let ok = host.prepare_show_later(index, handle, uploaded);
            // SAFETY: `i` uniquely claimed by `next.fetch_add(1)`.
            unsafe { out.write(i, ok) };
        }
    });
    (out.into_vec(), started.elapsed().as_nanos() as u64)
}

/// Input to Phase 2 parallel staging construction for one upload slot.
pub(crate) struct StageJob {
    pub(crate) resource: usize,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    pub(crate) first: u32,
    pub(crate) picking: Option<u64>,
    pub(crate) baking: bool,
}

/// Output of Phase 2 parallel staging construction.
pub(crate) struct StageOut {
    pub(crate) staging: Option<Arc<super::Staging>>,
    pub(crate) deferred: bool,
}

/// Builds detached `Staging` buffers (layout, `GetCopyableFootprints`, optional
/// GPU detile tables, and pooled/committed upload allocation + zeroing) in
/// parallel across `threads` workers. Returns `(results, wall_ns)`.
pub(crate) fn prepare_staging_batch(jobs: &[StageJob], threads: usize) -> (Vec<StageOut>, u64) {
    let count = jobs.len();
    if count == 0 {
        return (Vec::new(), 0);
    }
    let wall_start = std::time::Instant::now();
    if count == 1 || threads < 2 {
        let j = &jobs[0];
        let (staging, deferred) =
            super::build_staging_detached(j.resource as This, &j.copy, j.first, j.picking, j.baking);
        return (vec![StageOut { staging, deferred }], wall_start.elapsed().as_nanos() as u64);
    }
    let out = SyncSlots::<StageOut>::new(count);
    let next = AtomicUsize::new(0);
    let workers = threads.min(count).max(1);
    crate::land::each_texpar(threads, workers, &|_| {
        let _in_pass = WorkerInPass::enter();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            let j = &jobs[i];
            let (staging, deferred) =
                super::build_staging_detached(j.resource as This, &j.copy, j.first, j.picking, j.baking);
            // SAFETY: `i` was uniquely claimed by `next.fetch_add(1)`.
            unsafe { out.write(i, StageOut { staging, deferred }) };
        }
    });
    (out.into_vec(), wall_start.elapsed().as_nanos() as u64)
}

/// Generic two-phase wave executor (Phase 1 parallel check/hash -> Phase 2
/// parallel staging -> Phase 3 strictly ordered commit), shared with
/// differential tests to prove wave execution equals serial execution across
/// every outcome, cap, duplicate-resource, and early-break edge case.
#[cfg(test)]
pub(crate) fn run_wave_pipeline<In, Pre, Stg, FPre, FStage, FCommit>(
    inputs: &[In],
    chunk: usize,
    threads: usize,
    needs_stage: impl Fn(&Pre) -> bool,
    prepare: FPre,
    stage: FStage,
    mut commit: FCommit,
) -> bool
where
    In: Sync,
    Pre: Send + Sync,
    Stg: Send,
    FPre: Fn(&In) -> Pre + Sync,
    FStage: Fn(&In, &Pre) -> Stg + Sync,
    FCommit: FnMut(&In, Pre, Option<Stg>) -> bool,
{
    for wave in inputs.chunks(chunk.max(1)) {
        let n = wave.len();
        let pre_slots = SyncSlots::<Pre>::new(n);
        let next = AtomicUsize::new(0);
        let workers = threads.min(n).max(1);
        crate::land::each_texpar(threads, workers, &|_| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let p = prepare(&wave[i]);
                // SAFETY: `i` uniquely claimed.
                unsafe { pre_slots.write(i, p) };
            }
        });
        let pre_vec = pre_slots.into_vec();

        // Phase 2: stage all upload candidates in this wave in parallel.
        let stage_indices: Vec<usize> =
            pre_vec.iter().enumerate().filter_map(|(i, p)| needs_stage(p).then_some(i)).collect();
        let stg_vec = if stage_indices.is_empty() {
            Vec::new()
        } else {
            let stg_slots = SyncSlots::<Stg>::new(stage_indices.len());
            let next_s = AtomicUsize::new(0);
            let w_s = threads.min(stage_indices.len()).max(1);
            crate::land::each_texpar(threads, w_s, &|_| {
                loop {
                    let k = next_s.fetch_add(1, Ordering::Relaxed);
                    if k >= stage_indices.len() {
                        break;
                    }
                    let idx = stage_indices[k];
                    let s = stage(&wave[idx], &pre_vec[idx]);
                    // SAFETY: `k` uniquely claimed.
                    unsafe { stg_slots.write(k, s) };
                }
            });
            stg_slots.into_vec()
        };

        // Phase 3: commit in strict serial order, stopping cleanly on false.
        let mut stg_iter = stg_vec.into_iter();
        let mut next_stage_pos = 0usize;
        for (i, (inp, pre)) in wave.iter().zip(pre_vec).enumerate() {
            let stg = if stage_indices.get(next_stage_pos) == Some(&i) {
                next_stage_pos += 1;
                stg_iter.next()
            } else {
                None
            };
            if !commit(inp, pre, stg) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_default_off_and_parsing() {
        // Unset or 0 or invalid => OFF (0), preserving exact serial behaviour.
        assert_eq!(parse_threads(None, 16), 0);
        assert_eq!(parse_threads(Some(""), 16), 0);
        assert_eq!(parse_threads(Some("0"), 16), 0);
        assert_eq!(parse_threads(Some("off"), 16), 0);
        assert_eq!(parse_threads(Some("-1"), 16), 0);

        // "1" => auto (available / 4).clamp(2, 4), or 0 on single-core.
        assert_eq!(parse_threads(Some("1"), 1), 0);
        assert_eq!(parse_threads(Some("1"), 4), 2);
        assert_eq!(parse_threads(Some("1"), 8), 2);
        assert_eq!(parse_threads(Some("1"), 12), 3);
        assert_eq!(parse_threads(Some("1"), 16), 4);
        assert_eq!(parse_threads(Some("1"), 32), 4);

        // Explicit 2..=8 clamped safely.
        assert_eq!(parse_threads(Some("2"), 16), 2);
        assert_eq!(parse_threads(Some("6"), 16), 6);
        assert_eq!(parse_threads(Some("16"), 16), 8);
        assert_eq!(parse_threads(Some(" 4 "), 16), 4);
    }

    #[test]
    fn wall_scaling_preserves_sum_and_ratios() {
        let scaled = WaveTimings::scale_to_wall([400, 100, 200, 200, 100], 250);
        assert_eq!(scaled.look + scaled.view + scaled.map + scaled.same + scaled.prt, 250);
        assert_eq!(scaled.look, 100);
        assert_eq!(scaled.map, 50);
        assert_eq!(scaled.same, 50);
        assert_eq!(scaled.view, 25);
        assert_eq!(scaled.prt, 25);

        // Zero inputs never divide by zero.
        assert_eq!(WaveTimings::scale_to_wall([0; 5], 1000), WaveTimings::default());
        assert_eq!(WaveTimings::scale_to_wall([10, 20, 30, 40, 50], 0), WaveTimings::default());
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Kind {
        Skip,
        Unchanged,
        Away,
        NoMore,
        Nothing,
        Held,
        Same,
        Tabled,
        Ahead,
        Listed,
        Deferred,
    }

    #[derive(Clone, Debug)]
    struct SyntheticSlot {
        index: u32,
        resource: u32,
        bytes: u64,
        kind: Kind,
        payload: Vec<u8>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct SerialReport {
        served: bool,
        spent: u64,
        published: Vec<(u32, u64, Kind)>,
    }

    fn run_synthetic(slots: &[SyntheticSlot], byte_cap: u64, held_cap: u32, threads: usize) -> SerialReport {
        let mut spent = 0u64;
        let mut refused = 0u32;
        let mut published = Vec::new();
        let served = run_wave_pipeline(
            slots,
            CHUNK,
            threads,
            |pre: &(u64, bool)| pre.1,
            |s| {
                let h = super::super::digest(&s.payload).0 as u64;
                let needs_stage = matches!(s.kind, Kind::Ahead | Kind::Listed | Kind::Deferred);
                (h, needs_stage)
            },
            |s, &(h, _)| {
                let mut buf = vec![0u8; s.payload.len()];
                buf.copy_from_slice(&s.payload);
                (h ^ (buf.len() as u64), matches!(s.kind, Kind::Deferred))
            },
            |s, (h, _), stg| {
                if spent >= byte_cap {
                    return false;
                }
                match s.kind {
                    Kind::Skip => true,
                    Kind::Held => {
                        refused += 1;
                        published.push((s.index, h, Kind::Held));
                        refused <= held_cap
                    }
                    Kind::Deferred => {
                        let (_, deferred) = stg.expect("deferred slot was staged");
                        !deferred
                    }
                    Kind::Ahead | Kind::Listed => {
                        let (sh, _) = stg.expect("upload slot was staged");
                        spent += s.bytes;
                        published.push((s.index, sh ^ u64::from(s.resource), s.kind.clone()));
                        true
                    }
                    _ => {
                        published.push((s.index, h ^ u64::from(s.resource), s.kind.clone()));
                        true
                    }
                }
            },
        );
        SerialReport { served, spent, published }
    }

    fn make_synthetic_slots(count: usize, include_deferred_at: Option<usize>) -> Vec<SyntheticSlot> {
        let kinds = [
            Kind::Skip,
            Kind::Unchanged,
            Kind::Away,
            Kind::NoMore,
            Kind::Nothing,
            Kind::Held,
            Kind::Same,
            Kind::Tabled,
            Kind::Ahead,
            Kind::Listed,
        ];
        (0..count)
            .map(|i| {
                let kind = if include_deferred_at == Some(i) {
                    Kind::Deferred
                } else {
                    kinds[(i * 7 + 3) % kinds.len()].clone()
                };
                let len = 128 + ((i * 37) % 512);
                let payload: Vec<u8> = (0..len).map(|b| ((i * 13 + b * 5) & 0xff) as u8).collect();
                SyntheticSlot {
                    index: i as u32,
                    resource: (i % 97) as u32,
                    bytes: ((i % 8) as u64 + 1) * 4096,
                    kind,
                    payload,
                }
            })
            .collect()
    }

    #[test]
    fn wave_pipeline_matches_serial_all_outcomes() {
        let slots = make_synthetic_slots(512, None);
        let serial = run_synthetic(&slots, u64::MAX, 10_000, 1);
        let par2 = run_synthetic(&slots, u64::MAX, 10_000, 2);
        let par4 = run_synthetic(&slots, u64::MAX, 10_000, 4);
        assert!(serial.served);
        assert_eq!(serial, par2);
        assert_eq!(serial, par4);
    }

    #[test]
    fn wave_pipeline_matches_serial_caps_and_errors() {
        // Byte cap mid-wave
        let slots = make_synthetic_slots(300, None);
        assert_eq!(
            run_synthetic(&slots, 128 * 1024, 10_000, 1),
            run_synthetic(&slots, 128 * 1024, 10_000, 4),
        );
        // Held/refused cap mid-wave
        assert_eq!(
            run_synthetic(&slots, u64::MAX, 5, 1),
            run_synthetic(&slots, u64::MAX, 5, 4),
        );
        // Mid-wave staging deferral: must stop at exact slot with zero later publishes
        let slots_def = make_synthetic_slots(300, Some(91));
        let serial_def = run_synthetic(&slots_def, u64::MAX, 10_000, 1);
        let par_def = run_synthetic(&slots_def, u64::MAX, 10_000, 4);
        assert!(!serial_def.served);
        assert_eq!(serial_def, par_def);
        assert!(par_def.published.iter().all(|(idx, _, _)| *idx < 91));
    }

    #[test]
    fn parallel_fingerprint_and_mapped_match_serial() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const SLOTS: usize = 64;
        const TOTAL: usize = SLOTS * BLOCK;
        // SAFETY: private virtual reservation owned exclusively by this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>() };
        assert!(!base.is_null());
        for i in 0..SLOTS {
            // Commit 2/3 of blocks (with distinct patterns), leave 1/3 uncommitted ("away").
            if i % 3 != 0 {
                // SAFETY: inside our reservation.
                unsafe {
                    let p = base.add(i * BLOCK);
                    assert_eq!(VirtualAlloc(p.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), p.cast());
                    for off in (0..BLOCK).step_by(64) {
                        *p.add(off) = ((i * 17 + (off >> 6)) & 0xff) as u8;
                    }
                }
            }
        }
        let addrs: Vec<(u64, u64)> = (0..SLOTS).map(|i| (base as u64 + (i * BLOCK) as u64, BLOCK as u64)).collect();
        let serial: Vec<(u64, u64)> = addrs
            .iter()
            .map(|&(at, len)| {
                let mapped = super::super::mapped_bytes(at as *const u8, len as usize);
                let fp = if mapped > 0 { super::super::fingerprint(at, len) } else { 0 };
                (mapped, fp)
            })
            .collect();

        let par_slots = SyncSlots::<(u64, u64)>::new(SLOTS);
        let next = AtomicUsize::new(0);
        crate::land::each_texpar(4, 4, &|_| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= SLOTS {
                    break;
                }
                let (at, len) = addrs[i];
                let mapped = super::super::mapped_bytes(at as *const u8, len as usize);
                let fp = if mapped > 0 { super::super::fingerprint(at, len) } else { 0 };
                // SAFETY: `i` uniquely claimed.
                unsafe { par_slots.write(i, (mapped, fp)) };
            }
        });
        let parallel = par_slots.into_vec();

        // SAFETY: release our private reservation.
        unsafe { assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0) };

        assert_eq!(serial, parallel);
        assert!(serial.iter().enumerate().all(|(i, &(m, fp))| (i % 3 == 0) == (m == 0 && fp == 0)));
    }

    /// Release CPU microbenchmark (`cargo test -p victory-gpu --release --lib texture::par::tests::bench_texpar_wave_wall_time -- --ignored --nocapture`):
    /// models a realistic BOAT SPIN wave mix (recheck `fingerprint` + `mapped_bytes`
    /// + full-texture `digest` for `unchanged` + upload-buffer zeroing) on 1 thread
    /// vs 4 threads via `land::each_texpar`, verifying identical results and measuring
    /// wall-clock speedup.
    #[test]
    #[ignore]
    fn bench_texpar_wave_wall_time() {
        const RECHECKS: usize = 64; // 48 KiB fingerprint each
        const SAME_TEX: usize = 48; // 256 KiB full digest each (12 MiB)
        const ZERO_STG: usize = 16; // 256 KiB staging zeroing each (4 MiB)
        const TOTAL: usize = RECHECKS + SAME_TEX + ZERO_STG;
        const ITERS: usize = 25;

        let recheck_bufs: Vec<Vec<u8>> = (0..RECHECKS)
            .map(|i| (0..(48 << 10)).map(|b| ((i * 29 + b) & 0xff) as u8).collect())
            .collect();
        let same_bufs: Vec<Vec<u8>> = (0..SAME_TEX)
            .map(|i| (0..(256 << 10)).map(|b| ((i * 43 + (b >> 2)) & 0xff) as u8).collect())
            .collect();
        let mut zero_bufs: Vec<Vec<u8>> = (0..ZERO_STG).map(|_| vec![0xAAu8; 256 << 10]).collect();

        let run = |threads: usize, zero_ptrs: &[usize]| -> (Vec<u64>, std::time::Duration) {
            let mut last = Vec::new();
            let started = std::time::Instant::now();
            for _ in 0..ITERS {
                let out = SyncSlots::<u64>::new(TOTAL);
                let next = AtomicUsize::new(0);
                let workers = threads.min(TOTAL).max(1);
                crate::land::each_texpar(threads, workers, &|_| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= TOTAL {
                            break;
                        }
                        let val = if i < RECHECKS {
                            let buf = &recheck_bufs[i];
                            super::super::fingerprint(buf.as_ptr() as u64, buf.len() as u64)
                        } else if i < RECHECKS + SAME_TEX {
                            let buf = &same_bufs[i - RECHECKS];
                            let d = super::super::digest(buf).0;
                            (d as u64) ^ ((d >> 64) as u64)
                        } else {
                            let z = i - RECHECKS - SAME_TEX;
                            let ptr = zero_ptrs[z] as *mut u8;
                            // SAFETY: disjoint buffers per index `z`.
                            unsafe { std::ptr::write_bytes(ptr, 0, 256 << 10) };
                            1
                        };
                        // SAFETY: `i` uniquely claimed.
                        unsafe { out.write(i, val) };
                    }
                });
                last = out.into_vec();
            }
            (last, started.elapsed())
        };

        let zero_ptrs: Vec<usize> = zero_bufs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        // Warm up thread pool once.
        let _ = run(4, &zero_ptrs);

        let (res1, t1) = run(1, &zero_ptrs);
        let (res4, t4) = run(4, &zero_ptrs);
        assert_eq!(res1, res4, "parallel wave results must match serial bit-for-bit");
        let ms1 = t1.as_secs_f64() * 1e3 / ITERS as f64;
        let ms4 = t4.as_secs_f64() * 1e3 / ITERS as f64;
        let speedup = ms1 / ms4.max(1e-6);
        eprintln!(
            "bench_texpar_wave_wall_time ({TOTAL} slots/wave, {ITERS} iters): serial 1T = {ms1:.3} ms/wave, parallel 4T = {ms4:.3} ms/wave ({speedup:.2}x speedup)"
        );
    }

    #[test]
    fn mt_switch_default_off_and_scaling() {
        // Unset / 0 / invalid => OFF (0), preserving exact rel/v2.1-rc2 serial behaviour.
        assert_eq!(parse_mt_threads(None, 16), 0);
        assert_eq!(parse_mt_threads(Some(""), 16), 0);
        assert_eq!(parse_mt_threads(Some("0"), 16), 0);
        assert_eq!(parse_mt_threads(Some("auto"), 16), 0);

        // "1" => machine-scaled from available_parallelism, always <= avail/2,
        // >= 4 on 6-core/12-thread CPUs, capped at 8 for single-CCD X3D locality.
        assert_eq!(parse_mt_threads(Some("1"), 1), 0);
        assert_eq!(parse_mt_threads(Some("1"), 2), 0);
        assert_eq!(parse_mt_threads(Some("1"), 4), 2);
        assert_eq!(parse_mt_threads(Some("1"), 6), 2);
        assert_eq!(parse_mt_threads(Some("1"), 8), 3);
        assert_eq!(parse_mt_threads(Some("1"), 12), 4);
        assert_eq!(parse_mt_threads(Some("1"), 16), 6);
        assert_eq!(parse_mt_threads(Some("1"), 20), 7);
        assert_eq!(parse_mt_threads(Some("1"), 24), 8);
        assert_eq!(parse_mt_threads(Some("1"), 32), 8);
        for avail in 4..=64 {
            let t = scale_mt_threads(avail);
            assert!(t <= avail / 2, "scaled workers {t} exceeded half of {avail}");
            if avail >= 12 {
                assert!(t >= 4, "6-core+ ({avail}T) fell below 4 workers: {t}");
            }
        }

        // Explicit 2..=12 clamped cleanly.
        assert_eq!(parse_mt_threads(Some("2"), 16), 2);
        assert_eq!(parse_mt_threads(Some("8"), 16), 8);
        assert_eq!(parse_mt_threads(Some("24"), 32), 12);
    }

    #[test]
    fn distinct_slot_partition_preserves_duplicate_order() {
        // Items with repeated slot indices go to `dups` in exact original order;
        // unique slot indices go to `unique` with zero overlap.
        let items = vec![
            (10u32, "a"),
            (5, "b1"),
            (20, "c"),
            (5, "b2"),
            (30, "d"),
            (10, "a2"),
            (40, "e"),
            (5, "b3"),
        ];
        let (unique, dups) = partition_distinct_slots(items.clone(), |&(slot, _)| slot);
        assert_eq!(unique, vec![(20, "c"), (30, "d"), (40, "e")]);
        assert_eq!(dups, vec![(10, "a"), (5, "b1"), (5, "b2"), (10, "a2"), (5, "b3")]);

        // Verify final per-slot state after applying unique (in any order) + dups (in order)
        // matches applying `items` serially.
        let mut serial_state = std::collections::BTreeMap::new();
        for &(slot, val) in &items {
            serial_state.insert(slot, val);
        }
        let mut par_state = std::collections::BTreeMap::new();
        for &(slot, val) in unique.iter().rev() {
            par_state.insert(slot, val);
        }
        for &(slot, val) in &dups {
            par_state.insert(slot, val);
        }
        assert_eq!(serial_state, par_state);

        // Fast path when all indices are already distinct.
        let all_unique = vec![(1u32, 10), (2, 20), (3, 30)];
        let (u2, d2) = partition_distinct_slots(all_unique.clone(), |&(s, _)| s);
        assert_eq!(u2, all_unique);
        assert!(d2.is_empty());
    }

    #[test]
    fn mt_wave_pipeline_matches_serial_with_publish_prep() {
        // Differential test across 1, 2, 4, and 8 workers including parallel
        // publish-prep work and mid-wave caps/deferrals.
        let slots = make_synthetic_slots(512, None);
        let base = run_synthetic(&slots, 256 * 1024, 10_000, 1);
        for &w in &[2usize, 4, 8] {
            assert_eq!(base, run_synthetic(&slots, 256 * 1024, 10_000, w), "mismatch at {w} workers");
        }
        let slots_def = make_synthetic_slots(512, Some(137));
        let base_def = run_synthetic(&slots_def, u64::MAX, 10_000, 1);
        for &w in &[2usize, 4, 8] {
            assert_eq!(base_def, run_synthetic(&slots_def, u64::MAX, 10_000, w), "deferred mismatch at {w} workers");
        }
    }

    /// Release multicore scaling benchmark at 1, 2, 4, and 8 workers
    /// (`cargo test -p victory-gpu --release --lib texture::par::tests::bench_texpar_multicore_scaling -- --ignored --nocapture`):
    /// models all parallelized `VICTORY_TEXPAR_MT` stages in a BOAT-SPIN-mix wave:
    /// - Phase 1: recheck `fingerprint` + `mapped_bytes` + full `digest` (`unchanged`)
    /// - Phase 2: detached staging upload-buffer zeroing (`write_bytes`)
    /// - Publish prep: disjoint per-slot descriptor/flip preparation work
    /// Verifies bit-for-bit identical results across 1, 2, 4, and 8 workers and
    /// prints wall-clock ms/wave and speedup for each worker count.
    #[test]
    #[ignore]
    fn bench_texpar_multicore_scaling() {
        use windows_sys::Win32::System::Memory::*;
        const RECHECKS: usize = 64; // 48 KiB fingerprint each
        const SAME_TEX: usize = 48; // 256 KiB full digest each (12 MiB)
        const ZERO_STG: usize = 24; // 256 KiB staging zeroing each (6 MiB)
        const PUB_PREP: usize = 64; // 64 disjoint publish-prep / flip / mapped_bytes slots
        const TOTAL: usize = RECHECKS + SAME_TEX + ZERO_STG + PUB_PREP;
        const ITERS: usize = 30;
        const BLOCK: usize = 64 << 10;

        let recheck_bufs: Vec<Vec<u8>> = (0..RECHECKS)
            .map(|i| (0..(48 << 10)).map(|b| ((i * 29 + b) & 0xff) as u8).collect())
            .collect();
        let same_bufs: Vec<Vec<u8>> = (0..SAME_TEX)
            .map(|i| (0..(256 << 10)).map(|b| ((i * 43 + (b >> 2)) & 0xff) as u8).collect())
            .collect();
        let mut zero_bufs: Vec<Vec<u8>> = (0..ZERO_STG).map(|_| vec![0xAAu8; 256 << 10]).collect();

        // Private committed virtual pages for realistic `mapped_bytes` + publish-prep work.
        // SAFETY: owned private reservation released at end of test.
        let pub_base = unsafe { VirtualAlloc(std::ptr::null(), PUB_PREP * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>() };
        assert!(!pub_base.is_null());
        for i in 0..PUB_PREP {
            // SAFETY: inside our committed reservation.
            unsafe { *pub_base.add(i * BLOCK) = (i & 0xff) as u8 };
        }
        let pub_addrs: Vec<u64> = (0..PUB_PREP).map(|i| pub_base as u64 + (i * BLOCK) as u64).collect();
        let zero_ptrs: Vec<usize> = zero_bufs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();

        let run = |threads: usize| -> (Vec<u64>, std::time::Duration) {
            let mut last = Vec::new();
            let started = std::time::Instant::now();
            for _ in 0..ITERS {
                let out = SyncSlots::<u64>::new(TOTAL);
                let next = AtomicUsize::new(0);
                let workers = threads.min(TOTAL).max(1);
                crate::land::each_texpar(threads, workers, &|_| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= TOTAL {
                            break;
                        }
                        let val = if i < RECHECKS {
                            let buf = &recheck_bufs[i];
                            super::super::fingerprint(buf.as_ptr() as u64, buf.len() as u64)
                        } else if i < RECHECKS + SAME_TEX {
                            let buf = &same_bufs[i - RECHECKS];
                            let d = super::super::digest(buf).0;
                            (d as u64) ^ ((d >> 64) as u64)
                        } else if i < RECHECKS + SAME_TEX + ZERO_STG {
                            let z = i - RECHECKS - SAME_TEX;
                            let ptr = zero_ptrs[z] as *mut u8;
                            // SAFETY: disjoint buffers per index `z`.
                            unsafe { std::ptr::write_bytes(ptr, 0, 256 << 10) };
                            1
                        } else {
                            let p = i - RECHECKS - SAME_TEX - ZERO_STG;
                            let at = pub_addrs[p];
                            let mapped = super::super::mapped_bytes(at as *const u8, BLOCK);
                            let fp = super::super::fingerprint(at, 4096);
                            mapped ^ fp
                        };
                        // SAFETY: `i` uniquely claimed.
                        unsafe { out.write(i, val) };
                    }
                });
                last = out.into_vec();
            }
            (last, started.elapsed())
        };

        // Warm up pools at 2, 4, and 8 workers before timing.
        for &w in &[2usize, 4, 8] {
            let _ = run(w);
        }

        let (base_res, t1) = run(1);
        let ms1 = t1.as_secs_f64() * 1e3 / ITERS as f64;
        eprintln!(
            "bench_texpar_multicore_scaling ({TOTAL} slots/wave, {ITERS} iters): 1T = {ms1:.3} ms/wave (1.00x)"
        );
        for &w in &[2usize, 4, 8] {
            let (res, tw) = run(w);
            assert_eq!(base_res, res, "results at {w}T must match 1T bit-for-bit");
            let msw = tw.as_secs_f64() * 1e3 / ITERS as f64;
            let sp = ms1 / msw.max(1e-6);
            eprintln!(
                "bench_texpar_multicore_scaling ({TOTAL} slots/wave, {ITERS} iters): {w}T = {msw:.3} ms/wave ({sp:.2}x)"
            );
        }

        // SAFETY: release our private reservation.
        unsafe { assert_ne!(VirtualFree(pub_base.cast(), 0, MEM_RELEASE), 0) };
    }
}
