//! Opt-in fast path for GPU card-copy compare, fetch, and range-upload
//! orchestration (`VICTORY_COMPARE_FETCH_FAST=1`, strictly OFF when unset).
//!
//! Unset leaves `rel/v2.2-tester` (`a4007931e`) bit-identical. When enabled:
//! 1. **Double-buffered async copy-queue pre-fetch + bounded spin-before-event**:
//!    overlaps the next completed landing batch's PCIe readback DMA on the copy
//!    queue with the current batch's parallel CPU merge and cleanup, and polls
//!    short copy-queue DMA fences briefly (`<= 200 us`) before falling back to
//!    `SetEventOnCompletion` / `wait_host_fence` (preserving full stall &
//!    device-removal detection).
//! 2. **Single-pass 8-wide `differs` gather + coalesced readback `CopyBufferRegion`**:
//!    skips 8 unflagged 64 KiB pieces per bitwise OR, reuses scratch buffers,
//!    caches the immutable `CardWork::differs` pointer on `RelayFetch`, and
//!    coalesces contiguous / tiny-gap (`<= 4 KiB`, strictly read-only on GPU
//!    VRAM) same-buffer readback copies.
//! 3. **Zero-alloc `compare_plan` + lock-free `ANY_UNSURE` + O(N) `card_record` /
//!    `card_take` / `sender::taken`**: eliminates per-frame range rescans,
//!    range-vector cloning (`1.8+ MB/f`), per-group `Vec<bool>` allocations,
//!    and ~800/f empty `unsure` mutex locks.

use super::*;
use crate::shadow::Shadow;

/// Bounded copy-queue fetch fence spin before falling back to OS event wait.
pub(super) const FETCH_SPIN_US: u64 = 200;

/// Maximum read-only byte gap bridged when coalescing consecutive same-shadow
/// `CopyBufferRegion` readback commands into `RelayFetch`'s private readback
/// buffer. Gap bytes are never inspected or merged into title memory.
pub(super) const FETCH_COALESCE_GAP: usize = 4096;

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `VICTORY_COMPARE_FETCH_FAST=1` is active (strictly OFF when unset).
#[inline]
pub(crate) fn compare_fetch_fast() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_COMPARE_FETCH_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                spin_us = FETCH_SPIN_US,
                coalesce_gap = FETCH_COALESCE_GAP,
                "fast compare-fetch & card-copy path on (VICTORY_COMPARE_FETCH_FAST=1)"
            );
        }
        on
    })
}

#[cfg(test)]
pub(crate) fn with_compare_fetch_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_OVERRIDE.set(self.0);
        }
    }
    let prev = TEST_OVERRIDE.replace(Some(on));
    let _guard = Guard(prev);
    f()
}

/// Reusable scratch state owned exclusively by the `victory-relay` thread.
#[derive(Default)]
pub(super) struct RelayGatherScratch {
    pub(super) seen: FastSet<(usize, usize, usize)>,
    pub(super) flagged_rel: Vec<u32>,
    pub(super) wanted: Vec<(usize, u32)>,
    pub(super) keys: Vec<crate::land::Piece>,
    pub(super) dma_copies: Vec<(std::sync::Arc<Shadow>, usize, usize, u64)>,
}

/// A copy-queue fetch batch submitted asynchronously while the previous batch
/// merges and finishes cleanup on `victory-relay`.
pub(super) struct PrefetchedBatch {
    /// Which fetch slot (`0` = primary `RelayFetch` list/buffer, `1` = alt).
    pub(super) slot: usize,
    /// Value signalled on `RelayFetch::fence` behind this copy-queue DMA.
    pub(super) fence_val: u64,
    /// Exact validation fingerprint matching `LINE.line[..item_count]`.
    pub(super) first_flight_number: u64,
    pub(super) last_flight_number: u64,
    pub(super) item_count: usize,
    pub(super) flight_count: usize,
    /// Strong `Arc<Shadow>` refs + logical piece spans + readback buffer offsets.
    pub(super) pieces: Vec<(std::sync::Arc<Shadow>, usize, usize, u64)>,
    /// Logical fetched bytes (matching `CARD_STATS[4]`).
    pub(super) total: u64,
    /// Highest `sent_as` among the prefetched plans.
    pub(super) behind: u64,
    /// Total declared pieces counted in `CARD_STATS[2]`.
    pub(super) compared_pieces: u64,
}

/// Extra double-buffering & scratch state attached to `RelayFetch` only when
/// `VICTORY_COMPARE_FETCH_FAST=1` is enabled (always `None` when unset).
pub(super) struct FastRelayFetch {
    /// Cached immutable `(differs_ptr, differs_dwords)` from `CardWork::differs`.
    pub(super) differs: Option<(usize, usize)>,
    /// Secondary COPY command allocator/list for slot 1 (created lazily).
    pub(super) alt_list: Option<Prelude>,
    /// Secondary readback buffer `(resource, mapped_ptr, size)` for slot 1.
    pub(super) alt_buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Last `RelayFetch::fence` value submitted per slot (`0` = known idle).
    pub(super) slot_fence: [u64; 2],
    /// Slot index (`0` or `1`) used by the most recent submission.
    pub(super) last_slot: usize,
    /// Next batch currently in flight on the copy queue (not yet drained from `LINE`).
    pub(super) prefetched: Option<PrefetchedBatch>,
    /// Prefetched batch drained by `relay_worker` for the current `relay_land` call.
    pub(super) active_prefetch: Option<PrefetchedBatch>,
    /// Reused gather/coalesce scratch containers.
    pub(super) scratch: RelayGatherScratch,
}

impl Default for FastRelayFetch {
    fn default() -> Self {
        Self {
            differs: None,
            alt_list: None,
            alt_buffer: None,
            slot_fence: [0, 0],
            last_slot: 1, // so first non-prefetched submission picks slot 0
            prefetched: None,
            active_prefetch: None,
            scratch: RelayGatherScratch::default(),
        }
    }
}

/// Scans `differs[at .. at + pieces]` for odd (flagged) dwords using 8-wide
/// bitwise-OR fast-skipping and appends relative indices `0..pieces` into `out`.
///
/// Out-of-bounds indices (`at + p >= differs.len()`) are treated as flagged,
/// matching `differs.get((at + p) as usize).is_none_or(|&d| torn::flagged(d))`.
#[inline]
pub(super) fn scan_flagged_indices(differs: &[u32], at: u32, pieces: u32, out: &mut Vec<u32>) {
    let start = at as usize;
    let count = pieces as usize;
    if count == 0 {
        return;
    }
    let in_bounds = differs.len().saturating_sub(start).min(count);
    if in_bounds > 0 {
        let slice = &differs[start..start + in_bounds];
        let mut i = 0usize;
        while i + 8 <= slice.len() {
            let any = (slice[i]
                | slice[i + 1]
                | slice[i + 2]
                | slice[i + 3]
                | slice[i + 4]
                | slice[i + 5]
                | slice[i + 6]
                | slice[i + 7])
                & 1;
            if any != 0 {
                if slice[i] & 1 != 0 { out.push(i as u32); }
                if slice[i + 1] & 1 != 0 { out.push((i + 1) as u32); }
                if slice[i + 2] & 1 != 0 { out.push((i + 2) as u32); }
                if slice[i + 3] & 1 != 0 { out.push((i + 3) as u32); }
                if slice[i + 4] & 1 != 0 { out.push((i + 4) as u32); }
                if slice[i + 5] & 1 != 0 { out.push((i + 5) as u32); }
                if slice[i + 6] & 1 != 0 { out.push((i + 6) as u32); }
                if slice[i + 7] & 1 != 0 { out.push((i + 7) as u32); }
            }
            i += 8;
        }
        while i < slice.len() {
            if slice[i] & 1 != 0 {
                out.push(i as u32);
            }
            i += 1;
        }
    }
    for p in in_bounds..count {
        out.push(p as u32);
    }
}

/// Coalesces consecutive readback copies of the same source buffer whose byte
/// spans touch, overlap forward (`next_lo >= cur_lo`), or are separated by at
/// most `gap_limit` bytes into fewer `CopyBufferRegion` commands in `out`.
///
/// Updates each entry's destination readback offset (`pieces[i].3`) so that
/// `readback[pieces[i].3 .. pieces[i].3 + (hi - lo)]` holds the exact bytes
/// from `src[lo .. hi]`. Gap bytes are never inspected by callers.
///
/// Returns the total byte span required in the readback buffer (`>= logical_total`).
pub(super) fn coalesce_fetch_copies<T: Clone>(
    pieces: &mut [(T, usize, usize, u64)],
    same: impl Fn(&T, &T) -> bool,
    gap_limit: usize,
    out: &mut Vec<(T, usize, usize, u64)>,
) -> u64 {
    out.clear();
    if pieces.is_empty() {
        return 0;
    }
    let mut dma_total = 0u64;
    let mut i = 0usize;
    while i < pieces.len() {
        let copy = pieces[i].0.clone();
        let cur_lo = pieces[i].1;
        let mut cur_hi = pieces[i].2;
        let cur_dma_at = dma_total;
        pieces[i].3 = cur_dma_at;
        let mut j = i + 1;
        while j < pieces.len()
            && same(&copy, &pieces[j].0)
            && pieces[j].1 >= cur_lo
            && pieces[j].1 <= cur_hi.saturating_add(gap_limit)
        {
            pieces[j].3 = cur_dma_at + (pieces[j].1 - cur_lo) as u64;
            if pieces[j].2 > cur_hi {
                cur_hi = pieces[j].2;
            }
            j += 1;
        }
        out.push((copy, cur_lo, cur_hi, cur_dma_at));
        dma_total += (cur_hi - cur_lo) as u64;
        i = j;
    }
    dma_total
}

/// Zero-allocation equivalent of `landable(&fences, completed)` operating
/// directly on `&[Late]`. Returns `(count, first_blocking_fence)`.
#[inline]
pub(super) fn landable_items(items: &[Late], completed: u64) -> (usize, u64) {
    for (idx, item) in items.iter().enumerate() {
        if let Late::Run(flight) = item
            && flight.fence > completed
        {
            return (idx, flight.fence);
        }
    }
    (items.len(), 0)
}

/// Validates that `items[..item_count]` still holds the exact flights that were
/// prefetched (`first_num`, `last_num`, `flight_count`), and extends the drain
/// length over any immediately trailing non-`Run` items (`Late::Write` /
/// `Late::Signal`) that do not require a GPU fetch.
pub(super) fn match_prefetched_drain(
    items: &[Late],
    first_num: u64,
    last_num: u64,
    item_count: usize,
    flight_count: usize,
) -> Option<usize> {
    if item_count == 0 || items.len() < item_count || flight_count == 0 {
        return None;
    }
    let mut seen = 0usize;
    let mut first = None;
    let mut last = 0u64;
    for item in &items[..item_count] {
        if let Late::Run(flight) = item {
            if first.is_none() {
                first = Some(flight.number);
            }
            last = flight.number;
            seen += 1;
        }
    }
    if seen != flight_count || first != Some(first_num) || last != last_num {
        return None;
    }
    let mut drain = item_count;
    while drain < items.len() && !matches!(items[drain], Late::Run(_)) {
        drain += 1;
    }
    Some(drain)
}

/// Waits for `fence` to reach `target` with a zero-syscall fast path and a
/// bounded `FETCH_SPIN_US` micro-spin before falling back to `wait_host_fence`.
///
/// Returns `Ok(true)` if the fence had ALREADY reached `target` upon entry
/// (zero wait, zero kernel calls), or `Ok(false)` if we waited/spun for it.
/// Device removal (`u64::MAX`) immediately falls through to `wait_host_fence`
/// so full stall/removal diagnostics are preserved.
///
/// # Safety
/// The caller has exclusive use of `event` throughout the wait.
pub(super) unsafe fn wait_fetch_fence_fast(
    fence: &ID3D12Fence,
    target: u64,
    event: HANDLE,
    context: &'static str,
) -> windows::core::Result<bool> {
    // SAFETY: plain fence query.
    let completed = unsafe { fence.GetCompletedValue() };
    if fence_reached(completed, target) {
        return Ok(true);
    }
    if completed != u64::MAX {
        let start = std::time::Instant::now();
        let budget = std::time::Duration::from_micros(FETCH_SPIN_US);
        loop {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            // SAFETY: plain fence query.
            let now = unsafe { fence.GetCompletedValue() };
            if fence_reached(now, target) {
                return Ok(false);
            }
            if now == u64::MAX || start.elapsed() >= budget {
                break;
            }
        }
    }
    // SAFETY: caller guarantees exclusive event ownership.
    unsafe { wait_host_fence(fence, target, event, context)? };
    Ok(false)
}

/// Gathers flagged pieces across `plans` using 8-wide `differs` fast-skipping
/// and reused `scratch` containers. Returns `(logical_total_bytes, compared_pieces)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gather_plan_pieces_fast(
    plans: &[(&CardPlan, u64)],
    differs: &[u32],
    suspects: Option<&torn::Suspects>,
    had: Option<&crate::land::Had>,
    upcheck_on: bool,
    piece_join: bool,
    scratch: &mut RelayGatherScratch,
    pieces_out: &mut Vec<(std::sync::Arc<Shadow>, usize, usize, u64)>,
) -> (u64, u64) {
    use crate::land;
    scratch.seen.clear();
    pieces_out.clear();
    let mut total = 0u64;
    let mut compared_pieces = 0u64;
    let suspects_empty = suspects.is_none_or(|s| s.is_empty());
    let direct_single_pass = piece_join && suspects_empty;

    for &(plan, behind) in plans {
        if direct_single_pass {
            for r in plan.ranges.iter().filter(|r| !r.picked) {
                let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                if upcheck_on {
                    upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                }
                compared_pieces += u64::from(r.span.pieces);
                if !r.compared {
                    for p in 0..r.span.pieces {
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !scratch.seen.contains(&(copy, lo, hi)) {
                            if let Some(had) = had {
                                let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                if had.holds(behind, key) {
                                    land::count(land::stat::HAD, 1);
                                    land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                    if land::skip_on() {
                                        continue;
                                    }
                                }
                            }
                            if upcheck_on {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            scratch.seen.insert((copy, lo, hi));
                            pieces_out.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                } else {
                    scratch.flagged_rel.clear();
                    scan_flagged_indices(differs, r.at, r.span.pieces, &mut scratch.flagged_rel);
                    for &p in &scratch.flagged_rel {
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !scratch.seen.contains(&(copy, lo, hi)) {
                            if let Some(had) = had {
                                let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                if had.holds(behind, key) {
                                    land::count(land::stat::HAD, 1);
                                    land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                    if land::skip_on() {
                                        continue;
                                    }
                                }
                            }
                            if upcheck_on {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            scratch.seen.insert((copy, lo, hi));
                            pieces_out.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                }
            }
        } else {
            scratch.wanted.clear();
            for r in plan.ranges.iter().filter(|r| !r.picked) {
                let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                if !r.compared {
                    for p in 0..r.span.pieces {
                        scratch.wanted.push((copy, r.span.first + p));
                    }
                } else if suspects_empty {
                    scratch.flagged_rel.clear();
                    scan_flagged_indices(differs, r.at, r.span.pieces, &mut scratch.flagged_rel);
                    for &p in &scratch.flagged_rel {
                        scratch.wanted.push((copy, r.span.first + p));
                    }
                } else {
                    let id = r.shadow.id();
                    for p in 0..r.span.pieces {
                        let flagged = differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                        let wanted = suspects.map_or(flagged, |s| s.wanted((id, r.span.first + p), flagged));
                        if wanted {
                            scratch.wanted.push((copy, r.span.first + p));
                        }
                    }
                }
            }
            scratch.wanted.sort_unstable();
            scratch.wanted.dedup();
            if scratch.wanted.is_empty() {
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    if upcheck_on {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    compared_pieces += u64::from(r.span.pieces);
                }
                continue;
            }
            for r in plan.ranges.iter().filter(|r| !r.picked) {
                let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                if upcheck_on {
                    upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                }
                let start = scratch.wanted.partition_point(|&entry| entry < (copy, r.span.first));
                let end_piece = r.span.first + r.span.pieces;
                for &(c, piece) in &scratch.wanted[start..] {
                    if c != copy || piece >= end_piece {
                        break;
                    }
                    let p = piece - r.span.first;
                    let (lo, hi) = r.shadow.card_piece(&r.span, p);
                    if lo < hi && !scratch.seen.contains(&(copy, lo, hi)) {
                        if let Some(had) = had {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if had.holds(behind, key) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                        }
                        if upcheck_on {
                            upcheck::fetched(r.shadow.id(), lo);
                        }
                        scratch.seen.insert((copy, lo, hi));
                        pieces_out.push((r.shadow.clone(), lo, hi, total));
                        total += (hi - lo) as u64;
                    }
                }
                compared_pieces += u64::from(r.span.pieces);
            }
        }
    }
    (total, compared_pieces)
}

/// Staging growth quantum (16 MiB) used by both slot 0 (`f.buffer`) and
/// slot 1 (`ff.alt_buffer`) so both slots grow identically without 4 MiB
/// resize/MakeResident churn.
pub(super) const FETCH_SLOT_GROW_STEP: u64 = 16 << 20;

/// Returns `true` iff a copy-queue slot can accept a strictly non-blocking
/// lookahead prefetch of `dma_total` bytes without waiting on `ensure_slot_idle`
/// or allocating/resizing a staging buffer (`MakeResident`) or command list.
#[inline]
pub(super) fn prefetch_slot_ready(
    slot_fence: u64,
    fence_completed: u64,
    has_list: bool,
    buf_cap: u64,
    dma_total: u64,
) -> bool {
    if !has_list || buf_cap < dma_total {
        return false;
    }
    if slot_fence == 0 {
        return true;
    }
    fence_completed != u64::MAX && fence_reached(fence_completed, slot_fence)
}

/// Ensures slot `slot` (`0` or `1`) on `f` is idle before resetting its command
/// allocator/list or resizing its readback buffer.
///
/// # Safety
/// Called exclusively on the `victory-relay` thread with exclusive ownership of
/// `f.event`.
pub(super) unsafe fn ensure_slot_idle(f: &mut RelayFetch, slot: usize) -> windows::core::Result<()> {
    let Some(ff) = f.fast.as_mut() else {
        return Ok(());
    };
    let pending = ff.slot_fence[slot];
    if pending != 0 {
        // SAFETY: relay thread owns `f.event`.
        unsafe { wait_fetch_fence_fast(&f.fence, pending, f.event, "relay fetch slot recycle")? };
        ff.slot_fence[slot] = 0;
    }
    Ok(())
}

/// Records coalesced `CopyBufferRegion` commands on the copy queue for `slot`
/// (`0` = primary `f.list`/`f.buffer`, `1` = secondary `alt_list`/`alt_buffer`),
/// submits them, signals `f.fence`, and returns `(fence_val, mapped_data_ptr)`.
///
/// # Safety
/// Called exclusively on the `victory-relay` thread; `copy_queue` is `f.queue`;
/// all `Arc<Shadow>` buffers in `dma_copies` remain alive until `fence_val` completes.
pub(super) unsafe fn submit_copy_queue_slot(
    host: &Host,
    f: &mut RelayFetch,
    slot: usize,
    dma_total: u64,
    dma_copies: &[(std::sync::Arc<Shadow>, usize, usize, u64)],
) -> windows::core::Result<(u64, usize)> {
    // SAFETY: caller guarantees relay-thread ownership.
    unsafe { ensure_slot_idle(f, slot)? };
    let copy_queue = f.queue.clone().ok_or_else(windows::core::Error::empty)?;
    let (list, buffer, data) = if slot == 0 {
        if f.buffer.as_ref().is_none_or(|b| b.2 < dma_total) {
            let size = dma_total.next_multiple_of(FETCH_SLOT_GROW_STEP);
            f.buffer = host.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let (buffer, data, _) = f.buffer.clone().ok_or_else(windows::core::Error::empty)?;
        (f.list.clone(), buffer, data)
    } else {
        let ff = f.fast.as_mut().ok_or_else(windows::core::Error::empty)?;
        if ff.alt_list.is_none() {
            // SAFETY: plain D3D12 copy command allocator/list creation.
            let made = unsafe {
                (|| -> windows::core::Result<Prelude> {
                    let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    Ok((allocator, list))
                })()
            }?;
            ff.alt_list = Some(made);
        }
        if ff.alt_buffer.as_ref().is_none_or(|b| b.2 < dma_total) {
            let size = dma_total.next_multiple_of(FETCH_SLOT_GROW_STEP);
            ff.alt_buffer = host.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let list = ff.alt_list.clone().ok_or_else(windows::core::Error::empty)?;
        let (buffer, data, _) = ff.alt_buffer.clone().ok_or_else(windows::core::Error::empty)?;
        (list, buffer, data)
    };
    let (allocator, cmd_list) = list;
    f.sent += 1;
    let sent = f.sent;
    // SAFETY: `ensure_slot_idle` waited for prior work on this slot; buffers live.
    unsafe {
        allocator.Reset()?;
        cmd_list.Reset(&allocator, None)?;
        for (shadow, lo, hi, at) in dma_copies {
            cmd_list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
        }
        cmd_list.Close()?;
        let lists = [Some(cmd_list.cast::<ID3D12CommandList>()?)];
        copy_queue.ExecuteCommandLists(&lists);
        copy_queue.Signal(&f.fence, sent)?;
        last_file::sent(
            last_file::Queue::Copy,
            last_file::Fence::RelayFetch,
            &f.fence,
            sent,
            last_file::Held { lists: 1, ..Default::default() },
        );
    }
    if let Some(ff) = f.fast.as_mut() {
        ff.slot_fence[slot] = sent;
        ff.last_slot = slot;
    }
    Ok((sent, data))
}

impl Host {
    /// Non-blocking lookahead from `victory-relay`: if the next queued flights
    /// at the front of `LINE` have already completed on the GPU, gathers their
    /// flagged pieces under a microsecond `LINE` lock hold, drops `LINE`, and
    /// submits their coalesced copy-queue DMA into the alternate `RelayFetch`
    /// slot so it overlaps with the current batch's CPU merge and cleanup.
    pub(super) fn try_prefetch_next_relay(&self, fetch: &mut Option<RelayFetch>) {
        if !compare_fetch_fast() || torn::on() || upcheck::on() {
            return;
        }
        let Some(f) = fetch.as_mut() else {
            return;
        };
        if f.queue.is_none() {
            return;
        }
        let Some(ff) = f.fast.as_mut() else {
            return;
        };
        if ff.prefetched.is_some() {
            return;
        }
        let Some((differs_ptr, differs_dwords)) = ff.differs else {
            return;
        };
        // Strictly non-blocking check on the target slot BEFORE taking `LINE`
        // or gathering: if the slot fence is still busy or its list/buffer
        // isn't allocated yet, skip lookahead so `victory-relay` never blocks
        // on `ensure_slot_idle` or `MakeResident`.
        let slot = 1 - ff.last_slot;
        let slot_fence = ff.slot_fence[slot];
        let (has_list, buf_cap) = if slot == 0 {
            (true, f.buffer.as_ref().map_or(0, |b| b.2))
        } else {
            (ff.alt_list.is_some(), ff.alt_buffer.as_ref().map_or(0, |b| b.2))
        };
        let copy_completed = if slot_fence != 0 {
            // SAFETY: plain fence query.
            unsafe { f.fence.GetCompletedValue() }
        } else {
            0
        };
        if !prefetch_slot_ready(slot_fence, copy_completed, has_list, buf_cap, 1) {
            return;
        }
        if slot_fence != 0 {
            ff.slot_fence[slot] = 0;
        }
        // Quick lock-free check before touching `LINE`.
        // SAFETY: plain fence query.
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            return;
        }
        let gathering = std::time::Instant::now();
        let piece_join = compare_plan::piece_join();
        // SAFETY: `CardWork::differs` is immutable for the process lifetime;
        // every flight we inspect below has `flight.fence <= completed`.
        let differs = unsafe { std::slice::from_raw_parts(differs_ptr as *const u32, differs_dwords) };
        let mut pieces: Vec<(std::sync::Arc<Shadow>, usize, usize, u64)> = Vec::new();
        let gathered = {
            let line = line();
            if line.line.is_empty() {
                None
            } else {
                let (n, _) = landable_items(&line.line, completed);
                if n == 0 {
                    None
                } else {
                    let mut plans: Vec<(&CardPlan, u64)> = Vec::new();
                    let mut first_num = 0u64;
                    let mut last_num = 0u64;
                    let mut flight_count = 0usize;
                    for item in &line.line[..n] {
                        if let Late::Run(flight) = item {
                            if flight_count == 0 {
                                first_num = flight.number;
                            }
                            last_num = flight.number;
                            flight_count += 1;
                            // `flight.fence <= completed` guarantees `victory-send`
                            // has already finalized `flight.card` (`Some` or legitimately `None`).
                            if let Some(card) = flight.card.as_ref() {
                                plans.push((card, flight.fence));
                            }
                        }
                    }
                    if flight_count == 0 || plans.is_empty() {
                        None
                    } else {
                        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
                        let (total, compared_pieces) = gather_plan_pieces_fast(
                            &plans,
                            differs,
                            None,
                            None,
                            false,
                            piece_join,
                            &mut ff.scratch,
                            &mut pieces,
                        );
                        Some((first_num, last_num, n, flight_count, behind, total, compared_pieces))
                    }
                }
            }
        };
        let Some((first_flight_number, last_flight_number, item_count, flight_count, behind, mut total, compared_pieces)) =
            gathered
        else {
            return;
        };
        if pieces.is_empty() {
            return;
        }
        if crate::land::on() {
            ff.scratch.keys.clear();
            ff.scratch.keys.extend(
                pieces
                    .iter()
                    .map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
            total = 0;
            let ordered = crate::land::ordered(&ff.scratch.keys);
            let mut next_pieces = Vec::with_capacity(ordered.len());
            for (i, title, len) in ordered {
                let shadow = &pieces[i].0;
                let lo = title - shadow.span().0 as usize;
                let at = total;
                total += len as u64;
                next_pieces.push((shadow.clone(), lo, lo + len, at));
            }
            pieces = next_pieces;
        }
        let dma_total = coalesce_fetch_copies(
            &mut pieces,
            |a, b| std::sync::Arc::ptr_eq(a, b),
            FETCH_COALESCE_GAP,
            &mut ff.scratch.dma_copies,
        );
        crate::land::spent(crate::land::stat::GATHER, gathering);
        // Never reallocate/resize (`MakeResident`) a staging buffer inside
        // lookahead prefetch: skip if `dma_total` exceeds current slot capacity
        // and let Case 2 grow it on the timed path.
        if !prefetch_slot_ready(0, 0, has_list, buf_cap, dma_total) {
            ff.scratch.dma_copies.clear();
            return;
        }
        let dma_copies = std::mem::take(&mut ff.scratch.dma_copies);
        let submitting = std::time::Instant::now();
        // SAFETY: `relay_worker` exclusively owns `f` and its copy-queue slots;
        // `pieces` holds strong `Arc<Shadow>` refs for every source in `dma_copies`.
        let submitted = unsafe { submit_copy_queue_slot(self, f, slot, dma_total, &dma_copies) };
        RELAY_STATS[3].fetch_add(submitting.elapsed().as_micros() as u64, Ordering::Relaxed);
        if let Some(ff) = f.fast.as_mut() {
            ff.scratch.dma_copies = dma_copies;
            ff.scratch.dma_copies.clear();
            if let Ok((fence_val, _)) = submitted {
                ff.prefetched = Some(PrefetchedBatch {
                    slot,
                    fence_val,
                    first_flight_number,
                    last_flight_number,
                    item_count,
                    flight_count,
                    pieces,
                    total,
                    behind,
                    compared_pieces,
                });
            }
        }
    }

    /// Fast [`Host::relay_card_back`] under `VICTORY_COMPARE_FETCH_FAST=1`:
    /// - Consumes any already-submitted [`PrefetchedBatch`] (0 us wait when
    ///   overlapped DMA completed during the prior landing's merge/cleanup).
    /// - Caches immutable `CardWork::differs` (0 `CARD_WORK.lock()` per landing).
    /// - Uses 8-wide `differs` scan + single-pass gather + reused scratch buffers.
    /// - Coalesces contiguous and `<= 4 KiB` read-only same-shadow readback
    ///   `CopyBufferRegion` commands.
    /// - Uses `wait_fetch_fence_fast` (bounded 200 us spin before OS event).
    /// - Pre-submits the next completed batch on the alternate copy-queue slot
    ///   before running the parallel `land::jobs_mt` + `land::each_fast` merge.
    pub(super) fn relay_card_back_fast(
        &self,
        plans: &[(&CardPlan, u64)],
        fetch: &mut Option<RelayFetch>,
        meanwhile: &mut dyn FnMut(),
    ) {
        use crate::land;
        let gathering = std::time::Instant::now();
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!(
                "no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"
            ));
        };
        let differs_info = {
            let ff = f.fast.get_or_insert_with(FastRelayFetch::default);
            if ff.differs.is_none() {
                let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
                ff.differs = work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize));
            }
            ff.differs
        };
        if let Some(first) = plans.iter().map(|p| p.1).min() {
            f.had.landing(first);
        }
        if let Some((results, states_at)) = differs_info {
            // SAFETY: the compares of these plans have run, and their dwords
            // are not reused before `card_done`.
            unsafe { compare_plan::count_back(plans.iter().map(|p| p.0), results as *const u32, states_at) };
        }
        let differs = differs_info.map(|(ptr, dwords)| unsafe { std::slice::from_raw_parts(ptr as *const u32, dwords) });
        if let Some(differs) = differs {
            for &(plan, _) in plans {
                plan.picked_found(differs);
                plan.check_gpu_ro(differs);
            }
        }

        // Case 1: Pre-submitted async copy-queue fetch from the prior landing!
        let active_pf = f.fast.as_mut().and_then(|ff| ff.active_prefetch.take());
        if let Some(pf) = active_pf {
            let PrefetchedBatch {
                slot,
                fence_val,
                pieces,
                total,
                behind,
                compared_pieces,
                ..
            } = pf;
            crate::shadow::CARD_STATS[2].fetch_add(compared_pieces, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            for (shadow, lo, hi, _) in &pieces {
                traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
            }
            land::spent(land::stat::GATHER, gathering);
            meanwhile();
            let waiting = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let _card = crate::timeline::card_wait(None);
            // SAFETY: relay thread exclusively owns `f.fence` and `f.event`.
            let already_done = match unsafe {
                wait_fetch_fence_fast(&f.fence, fence_val, f.event, "relay fetch (copy queue prefetch)")
            } {
                Ok(done) => done,
                Err(e) => fail(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)"
                )),
            };
            let data = {
                let ff = f.fast.as_mut().unwrap();
                ff.slot_fence[slot] = 0;
                // Keep `last_slot = slot` so `try_prefetch_next_relay` uses `1 - slot`
                // and NEVER touches `slot`'s readback buffer while we merge from `data`.
                ff.last_slot = slot;
                if slot == 0 {
                    f.buffer.as_ref().expect("slot 0 readback buffer").1
                } else {
                    ff.alt_buffer.as_ref().expect("slot 1 readback buffer").1
                }
            };
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                if !already_done {
                    let us = waiting.elapsed().as_micros() as u64;
                    RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
                    CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                    CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
                }
            }
            // Overlap next completed batch's GPU DMA on `1 - slot` with our merge!
            self.try_prefetch_next_relay(fetch);
            Self::merge_fetched_fast(&pieces, data, behind, None);
            crate::shadow::relay_fetched(behind);
            return;
        }

        // Case 2: Fresh gather + coalesced fetch.
        let mut pieces: Vec<(std::sync::Arc<Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some(differs) = differs {
            let piece_join = compare_plan::piece_join();
            let upcheck_on = upcheck::on();
            let had_ref = if f.queue.is_some() { None } else { Some(&f.had) };
            let ff = f.fast.get_or_insert_with(FastRelayFetch::default);
            let (gathered_total, compared_pieces) = gather_plan_pieces_fast(
                plans,
                differs,
                Some(&f.suspects),
                had_ref,
                upcheck_on,
                piece_join,
                &mut ff.scratch,
                &mut pieces,
            );
            total = gathered_total;
            crate::shadow::CARD_STATS[2].fetch_add(compared_pieces, Ordering::Relaxed);
        }
        if land::on() && !pieces.is_empty() {
            let ff = f.fast.get_or_insert_with(FastRelayFetch::default);
            ff.scratch.keys.clear();
            ff.scratch.keys.extend(
                pieces
                    .iter()
                    .map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
            total = 0;
            let ordered = land::ordered(&ff.scratch.keys);
            let mut next_pieces = Vec::with_capacity(ordered.len());
            for (i, title, len) in ordered {
                let shadow = &pieces[i].0;
                let lo = title - shadow.span().0 as usize;
                let at = total;
                total += len as u64;
                next_pieces.push((shadow.clone(), lo, lo + len, at));
            }
            pieces = next_pieces;
        }
        land::spent(land::stat::GATHER, gathering);

        let check = (torn::on() && f.queue.is_some())
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        // Keep both staging slots resident without shrink/regrow MakeResident
        // thrashing while `VICTORY_COMPARE_FETCH_FAST=1` is active.
        if pieces.is_empty() {
            let after = match f.queue.is_some() || sender::ever_split() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }

        if f.queue.is_some() {
            let (slot, dma_total, dma_copies) = {
                let ff = f.fast.get_or_insert_with(FastRelayFetch::default);
                let slot = 1 - ff.last_slot;
                let dma_total = if let Some(check) = &check {
                    ff.scratch.dma_copies.clear();
                    let mut i = 0usize;
                    while i < check.copies.len() {
                        let (ref shadow, lo, mut hi, at) = check.copies[i];
                        let mut end_at = at + (hi - lo) as u64;
                        let mut j = i + 1;
                        while j < check.copies.len()
                            && std::sync::Arc::ptr_eq(shadow, &check.copies[j].0)
                            && check.copies[j].1 == hi
                            && check.copies[j].3 == end_at
                        {
                            hi = check.copies[j].2;
                            end_at = at + (hi - lo) as u64;
                            j += 1;
                        }
                        ff.scratch.dma_copies.push((shadow.clone(), lo, hi, at));
                        i = j;
                    }
                    check.total
                } else {
                    coalesce_fetch_copies(
                        &mut pieces,
                        |a, b| std::sync::Arc::ptr_eq(a, b),
                        FETCH_COALESCE_GAP,
                        &mut ff.scratch.dma_copies,
                    )
                };
                (slot, dma_total, std::mem::take(&mut ff.scratch.dma_copies))
            };
            let waiting = std::time::Instant::now();
            // SAFETY: relay thread exclusively owns `f` and its copy-queue slots.
            let submitted = unsafe { submit_copy_queue_slot(self, f, slot, dma_total, &dma_copies) };
            if let Some(ff) = f.fast.as_mut() {
                ff.scratch.dma_copies = dma_copies;
                ff.scratch.dma_copies.clear();
            }
            let (sent, data) = match submitted {
                Ok(pair) => pair,
                Err(e) => fail(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)"
                )),
            };
            meanwhile();
            #[cfg(feature = "diagnostics")]
            let _card = crate::timeline::card_wait(None);
            // SAFETY: relay thread owns `f.fence` and `f.event`.
            if let Err(e) = unsafe { wait_fetch_fence_fast(&f.fence, sent, f.event, "relay fetch (copy queue)") } {
                fail(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)"
                ));
            }
            if let Some(ff) = f.fast.as_mut() {
                ff.slot_fence[slot] = 0;
                ff.last_slot = slot;
            }
            let us = waiting.elapsed().as_micros() as u64;
            RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
            }
            // Launch next completed batch on `1 - slot` before parallel CPU merge!
            self.try_prefetch_next_relay(fetch);
            Self::merge_fetched_fast(&pieces, data, behind, check.as_ref());
            if let Some(f) = fetch.as_mut()
                && let Some(check) = &check
            {
                check.done(&mut f.suspects);
            }
            crate::shadow::relay_fetched(behind);
            return;
        }

        // Direct-queue fallback (only when no copy queue exists).
        let (dma_total, dma_copies) = {
            let ff = f.fast.get_or_insert_with(FastRelayFetch::default);
            let dma_total = coalesce_fetch_copies(
                &mut pieces,
                |a, b| std::sync::Arc::ptr_eq(a, b),
                FETCH_COALESCE_GAP,
                &mut ff.scratch.dma_copies,
            );
            (dma_total, std::mem::take(&mut ff.scratch.dma_copies))
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < dma_total) {
            let size = dma_total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({dma_total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        let ahead = line().target;
        let mut times = card_times::Stamps::default();
        // SAFETY: relay thread owns list/fence/event; buffers live.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &dma_copies {
                    times.kind(&list, card_times::Kind::LandingFetch, 0);
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                times.close(&list);
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                last_file::sent(
                    last_file::Queue::Direct,
                    last_file::Fence::RelayFetch,
                    &fence,
                    sent,
                    last_file::Held { lists: 1, ..Default::default() },
                );
                meanwhile();
                let _ = wait_fetch_fence_fast(&fence, sent, event, "relay fetch")?;
                Ok(after)
            })()
        };
        if let Some(ff) = f.fast.as_mut() {
            ff.scratch.dma_copies = dma_copies;
            ff.scratch.dma_copies.clear();
        }
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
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
        Self::merge_fetched_fast(&pieces, data, after, check.as_ref());
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        crate::shadow::relay_fetched(after);
    }

    /// Parallel merge helper for [`Host::relay_card_back_fast`]: uses adaptive
    /// block-aligned `land::jobs_mt`, lock-free `land::each_fast`, and a reused
    /// per-job `addressed` scratch vector.
    fn merge_fetched_fast(
        pieces: &[(std::sync::Arc<Shadow>, usize, usize, u64)],
        data: usize,
        after: u64,
        check: Option<&torn::Check>,
    ) {
        use crate::land;
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let written = if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs_mt(&titles, land::land_threads_count());
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each_fast(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = check {
                    for i in jobs[j].clone() {
                        // SAFETY: fetched bytes live at `data` until `each_fast` returns.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                let mut addressed: Vec<(usize, usize, usize)> = Vec::new();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    addressed.clear();
                    addressed.extend(run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)));
                    // SAFETY: fetched bytes at `data` are complete and immutable during merge.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            put.into_inner()
        } else {
            let mut title = Vec::new();
            let mut sum = 0u64;
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = check {
                    // SAFETY: fetched bytes live at `data`.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: fetched bytes at `data` are complete.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                sum += merged as u64;
            }
            sum
        };
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::compare_plan::{PlanRange, plan, plan_fast};
    use crate::shadow::{ANY_UNSURE, Unsure, card_runs_sorted_raw, joined_fast, joined_piece_runs};

    fn ref_joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        if ranges.len() <= 1 {
            return ranges;
        }
        ranges.sort();
        let mut w = 0usize;
        for r in 1..ranges.len() {
            let (from, to) = ranges[r];
            if from <= ranges[w].1 {
                ranges[w].1 = ranges[w].1.max(to);
            } else {
                w += 1;
                ranges[w] = (from, to);
            }
        }
        ranges.truncate(w + 1);
        ranges
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn compare_fetch_fast_defaults_off_when_unset() {
        if std::env::var_os("VICTORY_COMPARE_FETCH_FAST").is_none() {
            assert!(!compare_fetch_fast(), "VICTORY_COMPARE_FETCH_FAST must default to OFF when unset");
        }
        with_compare_fetch_fast(true, || assert!(compare_fetch_fast()));
        with_compare_fetch_fast(false, || assert!(!compare_fetch_fast()));
    }

    #[test]
    fn scan_flagged_indices_matches_reference_fuzz() {
        let mut seed = 0x5EED_C0DE_1234_5678u64;
        let mut fast_out = Vec::new();
        for trial in 0..400usize {
            let buf_len = (next_u64(&mut seed) % 512) as usize;
            let density = match trial % 5 {
                0 => 0,     // all clean
                1 => 20,    // ~5% flagged (HEAVY steady state)
                2 => 2,     // 50% flagged
                3 => 1,     // 100% flagged
                _ => 100,   // ~1% flagged
            };
            let differs: Vec<u32> = (0..buf_len)
                .map(|_| {
                    let upper = (next_u64(&mut seed) as u32) & !1u32;
                    let bit = if density != 0 && (next_u64(&mut seed) % density == 0) { 1u32 } else { 0u32 };
                    upper | bit
                })
                .collect();
            let at = (next_u64(&mut seed) % (buf_len as u64 + 16)) as u32;
            let pieces = (next_u64(&mut seed) % 96) as u32;
            let expected: Vec<u32> = (0..pieces)
                .filter(|&p| differs.get((at + p) as usize).is_none_or(|&d| torn::flagged(d)))
                .collect();
            fast_out.clear();
            scan_flagged_indices(&differs, at, pieces, &mut fast_out);
            assert_eq!(fast_out, expected, "trial={trial} buf_len={buf_len} at={at} pieces={pieces}");
        }
    }

    #[test]
    fn coalesce_fetch_copies_preserves_exact_bytes_fuzz() {
        let mut seed = 0xDEAD_BEEF_CAFE_0001u64;
        // 4 synthetic VRAM buffers of 512 KiB each.
        let vram: Vec<Vec<u8>> = (0usize..4)
            .map(|buf_id| {
                (0usize..(512 << 10))
                    .map(|i| ((i.wrapping_mul(31) ^ (buf_id * 97 + 13)) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut dma_out = Vec::new();
        for gap_limit in [0usize, 64, 4096] {
            for trial in 0usize..120 {
                let n = (next_u64(&mut seed) % 48) as usize;
                let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(n);
                let mut cur_buf = 0usize;
                let mut cur_off = 0usize;
                let mut logical_total = 0u64;
                for _ in 0..n {
                    if next_u64(&mut seed) % 6 == 0 {
                        cur_buf = (next_u64(&mut seed) % 4) as usize;
                        cur_off = (next_u64(&mut seed) % (256 << 10)) as usize & !15;
                    } else {
                        let gap = match next_u64(&mut seed) % 5 {
                            0 => 0,
                            1 => ((next_u64(&mut seed) % 64) as usize + 1) * 16,
                            2 => ((next_u64(&mut seed) % 256) as usize + 1) * 16,
                            3 => 8192,
                            _ => 0,
                        };
                        cur_off = cur_off.saturating_add(gap);
                    }
                    let len = (((next_u64(&mut seed) % 64) as usize + 1) * 256).min(65536);
                    if cur_off + len > vram[cur_buf].len() {
                        cur_buf = (cur_buf + 1) % 4;
                        cur_off = 0;
                    }
                    pieces.push((cur_buf, cur_off, cur_off + len, logical_total));
                    logical_total += len as u64;
                    cur_off += len;
                }
                let orig = pieces.clone();
                let dma_total = coalesce_fetch_copies(&mut pieces, |a, b| a == b, gap_limit, &mut dma_out);
                if gap_limit == 0 {
                    assert!(dma_total <= logical_total, "gap_limit=0 must never inflate dma_total");
                }
                assert!(
                    dma_total <= logical_total + (pieces.len().saturating_sub(1) * gap_limit) as u64,
                    "gap_limit={gap_limit} inflated dma_total beyond gap budget"
                );
                // Simulate GPU CopyBufferRegion into readback buffer.
                let mut readback = vec![0xAAu8; dma_total as usize];
                for &(buf_id, lo, hi, at) in &dma_out {
                    let len = hi - lo;
                    readback[at as usize..at as usize + len].copy_from_slice(&vram[buf_id][lo..hi]);
                }
                // Every piece's readback slice must be 100% bit-identical to VRAM[lo..hi].
                for (idx, (&(buf_id, lo, hi, at), &(o_buf, o_lo, o_hi, _))) in pieces.iter().zip(&orig).enumerate() {
                    assert_eq!((buf_id, lo, hi), (o_buf, o_lo, o_hi));
                    let len = hi - lo;
                    assert_eq!(
                        &readback[at as usize..at as usize + len],
                        &vram[buf_id][lo..hi],
                        "gap_limit={gap_limit} trial={trial} idx={idx}"
                    );
                }
                assert!(dma_out.len() <= pieces.len());
            }
        }
        // Targeted edge cases: backward offset, forward overlap, exact gap boundary, gap+1.
        let mut edge = vec![
            (0usize, 1024usize, 2048usize, 0u64),
            (0, 1536, 3072, 0),             // forward overlap -> coalesces into [1024, 3072)
            (0, 3072 + 4096, 3072 + 4096 + 512, 0), // exact gap == 4096 -> coalesces!
            (0, 3072 + 4096 + 512 + 4097, 3072 + 4096 + 512 + 4097 + 256, 0), // gap 4097 > 4096 -> splits!
            (0, 512, 1024, 0),              // backward offset -> splits!
            (1, 512, 1024, 0),              // different buffer -> splits!
        ];
        let orig_edge = edge.clone();
        let dma_total = coalesce_fetch_copies(&mut edge, |a, b| a == b, FETCH_COALESCE_GAP, &mut dma_out);
        assert_eq!(dma_out.len(), 4, "expected 4 coalesced DMAs, got {dma_out:?}");
        let mut readback = vec![0x55u8; dma_total as usize];
        for &(buf_id, lo, hi, at) in &dma_out {
            readback[at as usize..at as usize + (hi - lo)].copy_from_slice(&vram[buf_id][lo..hi]);
        }
        for (&(buf_id, lo, hi, at), &(o_buf, o_lo, o_hi, _)) in edge.iter().zip(&orig_edge) {
            assert_eq!((buf_id, lo, hi), (o_buf, o_lo, o_hi));
            assert_eq!(&readback[at as usize..at as usize + (hi - lo)], &vram[buf_id][lo..hi]);
        }
    }

    static UNSURE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn compare_plan_fast_matches_reference_fuzz() {
        let _unsure_guard = UNSURE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut seed = 0xC049_A1E5_9876_5432u64;
        for trial in 0..500usize {
            let n_copies = ((next_u64(&mut seed) % 8) + 1) as usize;
            let n_ranges = (next_u64(&mut seed) % 40) as usize;
            let mut ranges = Vec::with_capacity(n_ranges);
            for _ in 0..n_ranges {
                let copy = (next_u64(&mut seed) % n_copies as u64) as usize;
                let first = (next_u64(&mut seed) % 64) as u32;
                let pieces = (next_u64(&mut seed) % 32) as u32;
                let picked = next_u64(&mut seed) % 7 == 0;
                let marked = next_u64(&mut seed) % 4 != 0;
                let twin = next_u64(&mut seed) % 10 != 0;
                ranges.push(PlanRange { copy, first, pieces, picked, marked, twin });
            }
            let at = (next_u64(&mut seed) % 64) as u32;
            let room = at + (next_u64(&mut seed) % 256) as u32;
            let flown = trial % 2 == 0;
            let honour_mask = next_u64(&mut seed);
            let honoured = |c: usize| (honour_mask >> (c % 64)) & 1 != 0;
            let mut unsure_runs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_copies];
            if trial % 3 == 0 {
                for runs in &mut unsure_runs {
                    if next_u64(&mut seed) % 3 == 0 {
                        let mut u = Unsure::default();
                        for _ in 0..3 {
                            let f = (next_u64(&mut seed) % 64) as u32;
                            let n = ((next_u64(&mut seed) % 8) + 1) as u32;
                            u.add(f, n);
                        }
                        *runs = u.runs.clone();
                    }
                }
            }
            let has_unsure = |c: usize, p: u32| crate::host::compare_plan::has(&unsure_runs[c], p);
            let copy_unsure_empty = |c: usize| unsure_runs[c].is_empty();
            let ref_plan = plan(&ranges, at, room, flown, honoured, has_unsure);
            let fast_plan = plan_fast(&ranges, at, room, flown, honoured, copy_unsure_empty, has_unsure);
            assert_eq!(fast_plan.end, ref_plan.end, "end mismatch on trial={trial}");
            assert_eq!(fast_plan.ranges, ref_plan.ranges, "ranges mismatch on trial={trial}");
            assert_eq!(fast_plan.runs, ref_plan.runs, "runs mismatch on trial={trial}");
        }
    }

    #[test]
    fn unsure_any_counter_tracks_add_remove_drop_exact() {
        // Serialize against sibling tests that instantiate `Unsure` in parallel.
        let _unsure_guard = UNSURE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = ANY_UNSURE.load(Ordering::Acquire);
        {
            let mut u = Unsure::default();
            assert_eq!(u.add(10, 5), 5);
            assert_eq!(ANY_UNSURE.load(Ordering::Acquire), before + 5);
            // Overlapping add: only 3 new pieces (15, 16, 17).
            assert_eq!(u.add(12, 6), 3);
            assert_eq!(ANY_UNSURE.load(Ordering::Acquire), before + 8);
            // Partial remove in the middle (12..15 = 3 pieces).
            assert_eq!(u.remove(12, 3), 3);
            assert_eq!(ANY_UNSURE.load(Ordering::Acquire), before + 5);
            // Drop with 5 pieces still remaining must restore exact counter.
        }
        assert_eq!(ANY_UNSURE.load(Ordering::Acquire), before);
    }

    #[test]
    fn landable_items_and_prefetch_drain_validation() {
        let make_run = |number: u64, fence: u64| {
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
        };
        let items = vec![
            make_run(10, 100),
            Late::Signal(0x1000, 1),
            make_run(11, 105),
            Late::Signal(0x2000, 2),
            make_run(12, 110),
        ];
        let fences: Vec<Option<u64>> = items
            .iter()
            .map(|l| match l {
                Late::Run(f) => Some(f.fence),
                _ => None,
            })
            .collect();
        for completed in [0, 99, 100, 104, 105, 109, 110, 999, u64::MAX] {
            let expected = landable(&fences, completed);
            let (got, next_blocking) = landable_items(&items, completed);
            assert_eq!(got, expected, "completed={completed}");
            if got == 0 {
                assert_eq!(next_blocking, 100);
            }
        }
        // Exact prefetch of first flight [Run(10)] extends over trailing Signal(0x1000).
        assert_eq!(match_prefetched_drain(&items, 10, 10, 1, 1), Some(2));
        // Prefetch of [Run(10), Signal] stays 2 (stops at Run(11)).
        assert_eq!(match_prefetched_drain(&items, 10, 10, 2, 1), Some(2));
        // Prefetch of [Run(10), Signal, Run(11)] extends over trailing Signal(0x2000) -> 4.
        assert_eq!(match_prefetched_drain(&items, 10, 11, 3, 2), Some(4));
        // Wrong flight number or count is rejected safely.
        assert_eq!(match_prefetched_drain(&items, 99, 10, 1, 1), None);
        assert_eq!(match_prefetched_drain(&items, 10, 11, 2, 2), None);
        assert_eq!(match_prefetched_drain(&items, 10, 10, 9, 1), None);
    }

    #[test]
    fn card_dirty_card_runs_and_send_lay_equivalence() {
        let mut seed = 0x1122_3344_5566_7788u64;
        let mut raw = Vec::with_capacity(20_000);
        let mut at = 0usize;
        for i in 0..20_000usize {
            if i % 4000 == 0 {
                at = (next_u64(&mut seed) % 0x10_0000) as usize & !3;
            }
            let len = if i % 100 == 0 { 2048 } else { (((next_u64(&mut seed) % 8) + 1) * 4) as usize };
            raw.push((at, at + len));
            at += len + (((next_u64(&mut seed) % 4) + 1) * 4) as usize;
        }
        let j_ref = ref_joined(raw.clone());
        let j_fast = joined_fast(raw);
        assert_eq!(j_fast, j_ref);

        // CardSpan equivalence vs card_run + joined_piece_runs
        let start = 0x1000_3400usize;
        let buf_len = 64 << 20;
        let runs_ref = joined_piece_runs(
            j_ref
                .iter()
                .map(|&(a, b)| {
                    let to = b.min(buf_len);
                    let from = a.min(to.saturating_sub(1));
                    let first_base = start / 65536;
                    let first = ((start + from) / 65536 - first_base) as u32;
                    let end = ((start + to.saturating_sub(1)) / 65536 - first_base + 1) as u32;
                    crate::shadow::CardSpan {
                        from: from as u32,
                        to: to as u32,
                        first,
                        pieces: end - first,
                        skew: (start % 65536) as u32,
                    }
                })
                .collect(),
        );
        let runs_fast = card_runs_sorted_raw(start, buf_len, &j_fast);
        assert_eq!(runs_fast.len(), runs_ref.len());
        for (a, b) in runs_fast.iter().zip(&runs_ref) {
            assert_eq!((a.first, a.pieces, a.skew), (b.first, b.pieces, b.skew));
        }
    }

    #[test]
    fn compare_fetch_fast_release_bench() {
        // Reproduces exact HEAVY steady-state workload per frame:
        // - 6,473 pieces compared, 344 flagged (~5.3% density) across 11 landings
        // - 356 compare groups across 16 submissions
        // - 114,000 dirty ranges (941 long runs + ~113k short word runs)
        let mut seed = 0xCAFE_1234_ABCD_5678u64;

        // 1. Gather bench: 6,473 pieces, 344 flagged (11 landings x ~588 pieces)
        const PIECES_PER_FRAME: usize = 6473;
        let mut differs = vec![0u32; PIECES_PER_FRAME];
        let mut flagged_count = 0usize;
        for (i, d) in differs.iter_mut().enumerate() {
            let fold = ((i as u32).wrapping_mul(0x9E37_79B1)) & !1u32;
            let flag = if i % 19 == 0 {
                flagged_count += 1;
                1u32
            } else {
                0u32
            };
            *d = fold | flag;
        }
        let mut ranges_spec: Vec<(usize, u32, u32, u32)> = Vec::new(); // (copy, first, pieces, at)
        let mut cursor = 0u32;
        for g in 0..356usize {
            let remaining = PIECES_PER_FRAME as u32 - cursor;
            if remaining == 0 {
                break;
            }
            let len = if g == 355 { remaining } else { (18u32).min(remaining) };
            ranges_spec.push((g % 32, (g as u32) * 20, len, cursor));
            cursor += len;
        }

        let differs_slice: &[u32] = &differs;
        let mut best_gather_off = f64::MAX;
        let mut best_gather_on = f64::MAX;
        let mut out_rel = Vec::with_capacity(64);
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            let mut sum_off = 0usize;
            for _ in 0..10 {
                let flags: Vec<(usize, u32, bool)> = ranges_spec
                    .iter()
                    .flat_map(|&(copy, first, pieces, at)| {
                        (0..pieces).map(move |p| {
                            let f = differs_slice.get((at + p) as usize).is_none_or(|&d| torn::flagged(d));
                            (copy, first + p, f)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for &(copy, first, pieces, _) in &ranges_spec {
                    for p in 0..pieces {
                        if fetched.binary_search(&(copy, first + p)).is_ok() {
                            sum_off += 1;
                        }
                    }
                }
            }
            best_gather_off = best_gather_off.min(t0.elapsed().as_secs_f64() * 1e3 / 10.0);

            let t0 = std::time::Instant::now();
            let mut sum_on = 0usize;
            for _ in 0..10 {
                for &(_, _, pieces, at) in &ranges_spec {
                    out_rel.clear();
                    scan_flagged_indices(differs_slice, at, pieces, &mut out_rel);
                    sum_on += out_rel.len();
                }
            }
            best_gather_on = best_gather_on.min(t0.elapsed().as_secs_f64() * 1e3 / 10.0);
            assert_eq!(sum_on, sum_off);
            assert_eq!(sum_on, flagged_count * 10);
        }

        // 2. compare_plan::plan vs plan_fast bench: 16 submissions/frame = 6,473 pieces
        let plan_ranges: Vec<PlanRange> = ranges_spec
            .iter()
            .map(|&(copy, first, pieces, _)| PlanRange {
                copy,
                first,
                pieces,
                picked: false,
                marked: true,
                twin: true,
            })
            .collect();
        let mut best_plan_off = f64::MAX;
        let mut best_plan_on = f64::MAX;
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            let mut runs_off = 0usize;
            for _ in 0..10 {
                for chunk in plan_ranges.chunks(23) {
                    let p = plan(chunk, 0, 1 << 18, true, |_| true, |_, _| false);
                    runs_off += p.runs.len();
                }
            }
            best_plan_off = best_plan_off.min(t0.elapsed().as_secs_f64() * 1e3 / 10.0);

            let t0 = std::time::Instant::now();
            let mut runs_on = 0usize;
            for _ in 0..10 {
                for chunk in plan_ranges.chunks(23) {
                    let p = plan_fast(chunk, 0, 1 << 18, true, |_| true, |_| true, |_, _| false);
                    runs_on += p.runs.len();
                }
            }
            best_plan_on = best_plan_on.min(t0.elapsed().as_secs_f64() * 1e3 / 10.0);
            assert_eq!(runs_on, runs_off);
        }

        // 3. 114,000 dirty ranges: card_dirty (joined + clone vs joined_fast + Arc) + card_record (card_run + joined_piece_runs vs card_runs_sorted_raw)
        let mut dirty_raw = Vec::with_capacity(114_000);
        let mut off = 0usize;
        for i in 0..114_000usize {
            let len = if i % 120 == 0 { 20_480 } else { (((next_u64(&mut seed) % 8) + 1) * 4) as usize };
            dirty_raw.push((off, off + len));
            off += len + 16;
        }
        let mut best_dirty_off = f64::MAX;
        let mut best_dirty_on = f64::MAX;
        for _ in 0..10 {
            let src_a = dirty_raw.clone();
            let t0 = std::time::Instant::now();
            let j_off = ref_joined(src_a);
            let cloned = j_off.clone();
            let bytes_off: u64 = j_off.iter().map(|&(a, b)| (b - a) as u64).sum();
            let mut runs_off: Vec<crate::shadow::CardSpan> = Vec::new();
            for &(a, b) in &j_off {
                let to = b.min(256 << 20);
                let from = a.min(to.saturating_sub(1));
                let first = (from / 65536) as u32;
                let end = (to.saturating_sub(1) / 65536 + 1) as u32;
                let run = crate::shadow::CardSpan {
                    from: from as u32,
                    to: to as u32,
                    first,
                    pieces: end - first,
                    skew: 0,
                };
                match runs_off.last_mut() {
                    Some(last) if (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                    _ => runs_off.push(run),
                }
            }
            let runs_off = joined_piece_runs(runs_off);
            best_dirty_off = best_dirty_off.min(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box((bytes_off, cloned.len(), runs_off.len()));

            let src_b = dirty_raw.clone();
            let t0 = std::time::Instant::now();
            let j_on = std::sync::Arc::new(joined_fast(src_b));
            let shared = std::sync::Arc::clone(&j_on);
            let runs_on = card_runs_sorted_raw(0, 256 << 20, &j_on);
            best_dirty_on = best_dirty_on.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(runs_on.len(), runs_off.len());
            assert_eq!(shared.len(), j_off.len());
        }

        // 4. Coalescing 344 fetched pieces per frame -> CopyBufferRegion count reduction
        let mut fetch_pieces: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(344);
        let mut at = 0u64;
        for i in 0..344usize {
            let buf = i / 22; // ~16 active copies, runs of adjacent pieces
            let piece_idx = (i % 22) + (i % 22) / 6; // occasional 1-piece gap
            let lo = piece_idx * 65536;
            let hi = lo + 40_960; // ~40 KiB average (13.7 MB / 344 pieces)
            fetch_pieces.push((buf, lo, hi, at));
            at += (hi - lo) as u64;
        }
        // Adjacent full 64 KiB run case (typical multi-piece buffer)
        let mut adj_pieces: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(344);
        let mut at2 = 0u64;
        for i in 0..344usize {
            let buf = i / 24;
            let lo = (i % 24) * 65536;
            let hi = lo + 65536;
            adj_pieces.push((buf, lo, hi, at2));
            at2 += 65536;
        }
        let mut dma = Vec::new();
        let _ = coalesce_fetch_copies(&mut adj_pieces, |a, b| a == b, FETCH_COALESCE_GAP, &mut dma);
        let coalesced_adj = dma.len();
        let _ = coalesce_fetch_copies(&mut fetch_pieces, |a, b| a == b, FETCH_COALESCE_GAP, &mut dma);
        assert!(coalesced_adj <= 20, "adjacent 344 pieces should coalesce to <=20 copies, got {coalesced_adj}");

        println!(
            "[compare_fetch_fast BENCH 1 frame HEAVY] gather(6473p/344f): {best_gather_off:.4} ms -> {best_gather_on:.4} ms ({:.2}x) | \
             compare_plan(356g/6473p): {best_plan_off:.4} ms -> {best_plan_on:.4} ms ({:.2}x) | \
             dirty+card_runs(114k): {best_dirty_off:.4} ms -> {best_dirty_on:.4} ms ({:.2}x) | \
             fetch CopyBufferRegion(344 adj): 344 -> {coalesced_adj} ({:.1}x fewer)",
            best_gather_off / best_gather_on.max(1e-9),
            best_plan_off / best_plan_on.max(1e-9),
            best_dirty_off / best_dirty_on.max(1e-9),
            344.0 / coalesced_adj as f64,
        );
    }

    #[test]
    fn prefetch_slot_ready_skips_busy_or_undersized_slots() {
        assert_eq!(FETCH_SLOT_GROW_STEP, 16 << 20);
        // Idle slot with list & enough capacity -> ready.
        assert!(prefetch_slot_ready(0, 0, true, 16 << 20, 4 << 20));
        assert!(prefetch_slot_ready(5, 5, true, 16 << 20, 16 << 20));
        assert!(prefetch_slot_ready(5, 6, true, 16 << 20, 1));
        // Busy slot fence -> skip.
        assert!(!prefetch_slot_ready(5, 4, true, 16 << 20, 4 << 20));
        // Device removed (u64::MAX) -> skip.
        assert!(!prefetch_slot_ready(5, u64::MAX, true, 16 << 20, 4 << 20));
        // Missing alt list or buffer too small (would reallocate/MakeResident) -> skip.
        assert!(!prefetch_slot_ready(0, 0, false, 16 << 20, 4 << 20));
        assert!(!prefetch_slot_ready(0, 0, true, 0, 1));
        assert!(!prefetch_slot_ready(0, 0, true, 16 << 20, (16 << 20) + 1));
    }
}
