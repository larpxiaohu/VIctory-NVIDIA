//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

/// Opt-in fast path for descriptor view lookups, sharded texture-queue ingress,
/// pre-pass scratch reuse, and root-argument / table-hash acceleration
/// (`VICTORY_DESC_SLOT_FAST=1`; strictly off when unset).
pub(crate) fn desc_slot_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_DESC_SLOT_FAST");
        if on {
            tracing::info!(
                "VICTORY_DESC_SLOT_FAST=1: lock-free placed shapes, sharded texture-queue ingress, fast slot/root-arg checks enabled"
            );
        }
        on
    })
}

thread_local! {
    /// Set while this thread runs the pass over textures picked by index
    /// (`crate::draw::State::heap_textures`): its waits for the locks below
    /// are counted apart from other threads' ([`LOCK_WAITS`]).
    pub(crate) static IN_TEXTURE_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Nanoseconds threads waited for a lock another thread held, since the
/// last 5-second line: the queue of textures picked by index's
/// (`host::TextureQueue`) by the texture pass's thread and by the others
/// (the threads that note slot writes in it), then the table of views'
/// ([`VIEWS`]) likewise. Only waits are counted: a lock taken at once costs
/// nothing here (`try_lock` first).
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A wait for lock `which` (0: the texture queue's, 1: the views table's)
/// that began at `started` is over: counted in [`LOCK_WAITS`].
pub(crate) fn waited(which: usize, started: std::time::Instant) -> u64 {
    let other = usize::from(!IN_TEXTURE_PASS.get());
    let ns = started.elapsed().as_nanos() as u64;
    LOCK_WAITS[2 * which + other].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    ns
}

/// The places that take the lock of the queue of textures picked by index
/// (`host::TextureQueue`), counted apart in [`QUEUE_LOCK`].
pub(crate) mod queue_site {
    /// The pass asks what is known of a slot, or tells what came of it.
    pub(crate) const TELL: usize = 0;
    /// The pass takes the slots due and the queue's counts.
    pub(crate) const DUE: usize = 1;
    /// Slots made due by memory mapped, unmapped or written, by room on
    /// the card again, by levels waiting for it.
    pub(crate) const MADE_DUE: usize = 2;
    /// A slot's record made, copied in or made by a draw or the pass: the
    /// slot queued, kept, or taken out.
    pub(crate) const WRITE: usize = 3;
    /// A draw read the slot through a table: taken out.
    pub(crate) const TABLE: usize = 4;
    /// Slots made stale by a newer view of other memory: taken out.
    pub(crate) const STALE: usize = 5;
    /// Anything else (counts for the lines, the bakes' news).
    pub(crate) const OTHER: usize = 6;
    pub(crate) const COUNT: usize = 7;
}

/// Since the last 5-second line, by [`queue_site`]: the times the texture
/// queue's lock was taken; the nanoseconds threads waited for it; the
/// nanoseconds it was held by the places that hold it for many slots at a
/// time (the slots due, slots made due, stale views); and the times it was
/// not taken because what was asked would have changed nothing
/// (`host::QueueMarks`).
pub(crate) static QUEUE_LOCK: [[std::sync::atomic::AtomicU64; queue_site::COUNT]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; queue_site::COUNT] }; 4];

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

/// For tests: a shader-visible view heap of `count` descriptors in memory of
/// its own, as a title makes one; `None` if it is refused.
#[cfg(test)]
pub(crate) fn test_view_heap(count: u32) -> Option<This> {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let extended = Extended(
        HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 0 },
        Placement { address: 0, size: 0 },
    );
    let mut out: This = std::ptr::null();
    (create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut out) == crate::object::S_OK && !out.is_null()).then_some(out)
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let mut h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                {
                    let mut batch = host::QueueFlusher::new_unpublished(&mut h);
                    for i in pending.drain(..) {
                        batch.mirror(i, self.start + u64::from(i) * step, false);
                    }
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Conservative `[min_start, max_end]` bounding box over [`SHADER_HEAPS`]
/// (`[u64::MAX, 0]` when empty), updated under `SHADER_HEAPS.write()`: lets
/// `in_shader_heap` and `mirror` reject non-heap addresses without taking the
/// `SHADER_HEAPS` read lock (`VICTORY_INDIRECT_HEAP_FAST=1`).
#[cfg(windows)]
static SHADER_HEAP_BOUNDS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(windows)]
fn refresh_shader_heap_bounds(heaps: &[(u64, u64, usize)]) {
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    for &(start, end, _) in heaps {
        min_start = min_start.min(start);
        max_end = max_end.max(end);
    }
    SHADER_HEAP_BOUNDS[0].store(min_start, std::sync::atomic::Ordering::Release);
    SHADER_HEAP_BOUNDS[1].store(max_end, std::sync::atomic::Ordering::Release);
}

#[cfg(windows)]
fn mirror_in_heaps(heaps: &[(u64, u64, usize)], handle: u64) {
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock the caller holds.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            host.mirror(index, handle, false);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    if crate::heap_marks::indirect_heap_fast() {
        let min = SHADER_HEAP_BOUNDS[0].load(std::sync::atomic::Ordering::Acquire);
        let max = SHADER_HEAP_BOUNDS[1].load(std::sync::atomic::Ordering::Acquire);
        if handle < min || handle >= max {
            return;
        }
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    mirror_in_heaps(&heaps, handle);
}

/// Mirrors a sequence of `(dst, count)` ranges of stride `step`, hoisting
/// `SHADER_HEAPS` lookup and batching [`host::QueueFlusher`] across consecutive
/// ranges targeting the same shader-visible heap (hand-ported from upstream
/// `029e24a8b`, `qlfu`, GPL-3.0-or-later; gated behind `VICTORY_QUEUE_SNAPSHOT=1`).
#[cfg(windows)]
fn mirror_ranges(step: u64, ranges: impl Iterator<Item = (u64, u32)>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.is_empty() {
        return;
    }
    struct Active<'a> {
        start: u64,
        end: u64,
        heap: &'a Heap,
        batch: Option<host::QueueFlusher<'a>>,
    }
    fn mirror_into<'a>(
        step: u64,
        heap: &'a Heap,
        batch: &mut Option<host::QueueFlusher<'a>>,
        first: u32,
        dst: u64,
        count: u32,
    ) {
        if let Some(batch) = batch.as_mut() {
            for i in 0..count {
                let index = first + i;
                if index >= heap.desc.count {
                    break;
                }
                batch.mirror(index, dst + u64::from(i) * step, false);
            }
            return;
        }
        if let Some(host) = heap.host.get() {
            if let Some(host) = host {
                let mut b = host::QueueFlusher::new(host);
                for i in 0..count {
                    let index = first + i;
                    if index >= heap.desc.count {
                        break;
                    }
                    b.mirror(index, dst + u64::from(i) * step, false);
                }
                *batch = Some(b);
            }
            return;
        }
        let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
        match heap.host.get() {
            None => {
                let avail = heap.desc.count.saturating_sub(first).min(count);
                pending.extend(first..first + avail);
            }
            Some(host) => {
                drop(pending);
                if let Some(host) = host {
                    let mut b = host::QueueFlusher::new(host);
                    for i in 0..count {
                        let index = first + i;
                        if index >= heap.desc.count {
                            break;
                        }
                        b.mirror(index, dst + u64::from(i) * step, false);
                    }
                    *batch = Some(b);
                }
            }
        }
    }
    let mut active: Option<Active<'_>> = None;
    for (dst, count) in ranges {
        if count == 0 {
            continue;
        }
        let Some(len) = u64::from(count).checked_mul(step) else {
            continue;
        };
        let Some(range_end) = dst.checked_add(len) else {
            continue;
        };
        if let Some(cur) = active.as_mut()
            && dst >= cur.start
            && range_end <= cur.end
            && let Some(first) = cur.heap.index(dst)
            && increment(cur.heap.desc.kind).map(u64::from) == Some(step)
            && dst - cur.start == u64::from(first) * step
        {
            mirror_into(step, cur.heap, &mut cur.batch, first, dst, count);
            continue;
        }
        active = None;
        let mut overlaps = heaps.iter().filter(|&&(start, end, _)| dst < end && start < range_end);
        let Some(&(start, end, at)) = overlaps.next() else {
            continue;
        };
        if dst < start || range_end > end || overlaps.next().is_some() {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the `SHADER_HEAPS` lock we hold here.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(first) = heap.index(dst) else {
            continue;
        };
        let Some(heap_step) = increment(heap.desc.kind).map(u64::from) else {
            continue;
        };
        if heap_step != step || dst - start != u64::from(first) * step {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        let mut batch = heap.host.get().and_then(|h| h.as_ref()).map(host::QueueFlusher::new);
        mirror_into(step, heap, &mut batch, first, dst, count);
        let disjoint = !heaps.iter().any(|&(s, e, a)| a != at && s < end && start < e);
        if disjoint {
            active = Some(Active { start, end, heap, batch });
        }
    }
}

/// Hoisted `SHADER_HEAPS` mirroring for [`copy`] under `VICTORY_DESC_SLOT_FAST=1`:
/// acquires `SHADER_HEAPS.read()` once across all ranges and calls `host.mirror`
/// directly without `QueueBatch`'s per-slot `SeqCst` fences (slot-sharded
/// `QueueIngress` handles texture-queue updates lock-free of the global queue lock).
#[cfg(windows)]
fn mirror_ranges_fast(step: u64, ranges: impl Iterator<Item = (u64, u32)>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.is_empty() {
        return;
    }
    struct Active<'a> {
        start: u64,
        end: u64,
        heap: &'a Heap,
    }
    fn mirror_into(step: u64, heap: &Heap, first: u32, dst: u64, count: u32) {
        if let Some(host) = heap.host.get() {
            if let Some(host) = host {
                for i in 0..count {
                    let index = first + i;
                    if index >= heap.desc.count {
                        break;
                    }
                    host.mirror(index, dst + u64::from(i) * step, false);
                }
            }
            return;
        }
        let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
        match heap.host.get() {
            None => {
                let avail = heap.desc.count.saturating_sub(first).min(count);
                pending.extend(first..first + avail);
            }
            Some(host) => {
                drop(pending);
                if let Some(host) = host {
                    for i in 0..count {
                        let index = first + i;
                        if index >= heap.desc.count {
                            break;
                        }
                        host.mirror(index, dst + u64::from(i) * step, false);
                    }
                }
            }
        }
    }
    let mut active: Option<Active<'_>> = None;
    for (dst, count) in ranges {
        if count == 0 {
            continue;
        }
        let Some(len) = u64::from(count).checked_mul(step) else {
            continue;
        };
        let Some(range_end) = dst.checked_add(len) else {
            continue;
        };
        if let Some(cur) = active.as_ref()
            && dst >= cur.start
            && range_end <= cur.end
            && let Some(first) = cur.heap.index(dst)
            && increment(cur.heap.desc.kind).map(u64::from) == Some(step)
            && dst - cur.start == u64::from(first) * step
        {
            mirror_into(step, cur.heap, first, dst, count);
            continue;
        }
        active = None;
        let mut overlaps = heaps.iter().filter(|&&(start, end, _)| dst < end && start < range_end);
        let Some(&(start, end, at)) = overlaps.next() else {
            continue;
        };
        if dst < start || range_end > end || overlaps.next().is_some() {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the `SHADER_HEAPS` lock we hold here.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(first) = heap.index(dst) else {
            continue;
        };
        let Some(heap_step) = increment(heap.desc.kind).map(u64::from) else {
            continue;
        };
        if heap_step != step || dst - start != u64::from(first) * step {
            for i in 0..u64::from(count) {
                mirror_in_heaps(&heaps, dst + i * step);
            }
            continue;
        }
        mirror_into(step, heap, first, dst, count);
        let disjoint = !heaps.iter().any(|&(s, e, a)| a != at && s < end && start < e);
        if disjoint {
            active = Some(Active { start, end, heap });
        }
    }
}

/// Mirrors `count` consecutive descriptors of stride `step` starting at `dst`,
/// hoisting the `SHADER_HEAPS` lookup when
/// `count > 1` and the range lies inside a single shader-visible heap.
#[cfg(windows)]
fn mirror_range(dst: u64, count: u32, step: u64) {
    if count == 0 {
        return;
    }
    if count == 1 {
        mirror(dst);
        return;
    }
    let Some(len) = u64::from(count).checked_mul(step) else {
        return;
    };
    let Some(range_end) = dst.checked_add(len) else {
        return;
    };
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut overlaps = heaps.iter().filter(|&&(start, end, _)| dst < end && start < range_end);
    let Some(&(start, end, at)) = overlaps.next() else {
        return;
    };
    if dst < start || range_end > end || overlaps.next().is_some() {
        drop(heaps);
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(first) = heap.index(dst) else {
        return;
    };
    let Some(heap_step) = increment(heap.desc.kind).map(u64::from) else {
        return;
    };
    if heap_step != step || dst - start != u64::from(first) * step {
        drop(heaps);
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        return;
    }
    let batch_on = host::queue_snapshot_active();
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            if batch_on {
                let mut batch = host::QueueFlusher::new(host);
                for i in 0..count {
                    let index = first + i;
                    if index >= heap.desc.count {
                        break;
                    }
                    batch.mirror(index, dst + u64::from(i) * step, false);
                }
            } else {
                for i in 0..count {
                    let index = first + i;
                    if index >= heap.desc.count {
                        break;
                    }
                    host.mirror(index, dst + u64::from(i) * step, false);
                }
            }
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => {
            let avail = heap.desc.count.saturating_sub(first).min(count);
            pending.extend(first..first + avail);
        }
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                if batch_on {
                    let mut batch = host::QueueFlusher::new(host);
                    for i in 0..count {
                        let index = first + i;
                        if index >= heap.desc.count {
                            break;
                        }
                        batch.mirror(index, dst + u64::from(i) * step, false);
                    }
                } else {
                    for i in 0..count {
                        let index = first + i;
                        if index >= heap.desc.count {
                            break;
                        }
                        host.mirror(index, dst + u64::from(i) * step, false);
                    }
                }
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// Whether `victory-heap-sync` is gated behind `VICTORY_SUBMIT_SPLIT=1`'s
/// sender thread (`VICTORY_SPLIT_HEAP_SYNC=1`; off by default: rounds run
/// immediately as asked).
///
/// With `VICTORY_SUBMIT_SPLIT=1` (`VICTORY_SUBMIT_SPLIT_DEPTH=4`), the
/// preparing thread calls [`begin_sync_heaps`] for submissions N+1..N+4
/// before `victory-send` has even submitted submission N to D3D12
/// (`ExecuteCommandLists`), overwriting live shader-visible bindless
/// descriptors under submission N and causing trees/textures to flicker.
/// When enabled, `victory-heap-sync` completes the head unsent submission's
/// round (so submission N overlaps with preparing as usual), then pauses
/// further rounds and speculative `sync_early()` ticks until `victory-send`
/// executes submission N and advances the gate to submission N+1 (or
/// `u64::MAX` when no unsent submission remains).
#[cfg(windows)]
pub(crate) fn split_heap_sync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::flicker_diag::parse_rt_default_flag(
            std::env::var("VICTORY_SPLIT_HEAP_SYNC").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// Highest descriptor-sync round `victory-heap-sync` may run while
/// `VICTORY_SPLIT_HEAP_SYNC=1` is active (`u64::MAX`: ungated, no unsent
/// published submission in `SENDS`). Always updated under `SYNC_ROUNDS.0`
/// before notifying `SYNC_ROUNDS.1` so no wakeup can be lost.
#[cfg(windows)]
static SYNC_ALLOWED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Counters for `VICTORY_SPLIT_HEAP_SYNC=1`:
/// `[0]` rounds held behind an unsent head submission,
/// `[1]` speculative `sync_early()` rounds suppressed while unsent submissions stood in `SENDS`,
/// `[2]` superseded rounds coalesced when advancing up to `asked.min(allowed)`.
#[cfg(windows)]
pub(crate) static SPLIT_HEAP_SYNC_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Updates the `VICTORY_SPLIT_HEAP_SYNC=1` round gate (`u64::MAX` = ungated)
/// and wakes `victory-heap-sync`. Lock order: caller may hold `SENDS.state`;
/// this acquires `SYNC_ROUNDS.0` alone.
#[cfg(windows)]
pub(crate) fn set_heap_sync_gate(allowed: u64) {
    if !split_heap_sync() {
        return;
    }
    let _guard = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    SYNC_ALLOWED.store(allowed, std::sync::atomic::Ordering::Release);
    drop(_guard);
    SYNC_ROUNDS.1.notify_all();
}

/// Pure gate step for `victory-heap-sync` (`VICTORY_SPLIT_HEAP_SYNC=1`):
/// given `(asked, done, allowed)`, returns `Some(target_done)` if a requested
/// round may run now (`done < asked && done < allowed`), or `None` if either
/// no round is pending or the next round is held behind an unsent submission.
#[cfg(windows)]
#[inline]
fn split_gate_target(asked: u64, done: u64, allowed: u64, gated: bool) -> Option<u64> {
    if gated {
        (done < asked && done < allowed).then(|| asked.min(allowed))
    } else {
        (asked != done).then(|| done + 1)
    }
}

/// The thread's work: `(asked, done)`.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());
/// Lock-free mirrors of `SYNC_ROUNDS` (`VICTORY_INDIRECT_HEAP_FAST=1`):
/// written only while holding `SYNC_ROUNDS.0` lock and read lock-free on fast paths.
#[cfg(windows)]
static SYNC_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static SYNC_STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static SYNC_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
impl SyncedHeaps {
    /// The round number this handle waits for (`None` if synced inline).
    pub(crate) fn round(&self) -> Option<u64> {
        self.0
    }
}

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            // (The submitting thread waits for its rounds.)
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            let gated = split_heap_sync();
            let fast = crate::heap_marks::indirect_heap_fast() && !gated;
            /// A round is over, however it ends.
            struct Over(u64);
            impl Drop for Over {
                fn drop(&mut self) {
                    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    if r.1 < self.0 {
                        r.1 = self.0;
                    } else {
                        r.1 += 1;
                    }
                    SYNC_DONE.store(r.1, std::sync::atomic::Ordering::Release);
                    drop(r);
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut allowed = if gated {
                    SYNC_ALLOWED.load(std::sync::atomic::Ordering::Acquire)
                } else {
                    u64::MAX
                };
                let mut target = split_gate_target(r.0, r.1, allowed, gated);
                while target.is_none() {
                    if gated && r.1 < r.0 && r.1 >= allowed {
                        SPLIT_HEAP_SYNC_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        allowed = SYNC_ALLOWED.load(std::sync::atomic::Ordering::Acquire);
                        target = split_gate_target(r.0, r.1, allowed, gated);
                        continue;
                    }
                    if gated && allowed != u64::MAX {
                        SPLIT_HEAP_SYNC_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        allowed = SYNC_ALLOWED.load(std::sync::atomic::Ordering::Acquire);
                        target = split_gate_target(r.0, r.1, allowed, gated);
                        continue;
                    }
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        allowed = if gated {
                            SYNC_ALLOWED.load(std::sync::atomic::Ordering::Acquire)
                        } else {
                            u64::MAX
                        };
                        target = split_gate_target(r.0, r.1, allowed, gated);
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    allowed = if gated {
                        SYNC_ALLOWED.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        u64::MAX
                    };
                    target = split_gate_target(r.0, r.1, allowed, gated);
                    if over.timed_out() {
                        if gated && allowed != u64::MAX {
                            SPLIT_HEAP_SYNC_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                        break;
                    }
                }
                let target = target.map(|tgt| {
                    let t = if fast { r.0 } else { tgt };
                    if gated
                        && let Some(skipped) = t.checked_sub(r.1 + 1)
                        && skipped > 0
                    {
                        SPLIT_HEAP_SYNC_STATS[2].fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
                    }
                    let prev_started = SYNC_STARTED.load(std::sync::atomic::Ordering::Relaxed);
                    SYNC_STARTED.store(prev_started.max(t), std::sync::atomic::Ordering::SeqCst);
                    t
                });
                drop(r);
                priority.keep();
                let _over = target.map(|tgt| {
                    last = std::time::Instant::now();
                    Over(tgt)
                });
                let _round =
                    crate::timeline::span(if target.is_some() { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    // Lock-free `SYNC_ASKED`/`SYNC_STARTED` reuse stays valid under
    // `VICTORY_SPLIT_HEAP_SYNC=1`; only the worker loop's `target` coalescing
    // needs to respect `SYNC_ALLOWED`.
    let fast = crate::heap_marks::indirect_heap_fast();
    if fast {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let asked = SYNC_ASKED.load(std::sync::atomic::Ordering::Acquire);
        let started = SYNC_STARTED.load(std::sync::atomic::Ordering::SeqCst);
        if asked > 0 && asked > started {
            return SyncedHeaps(Some(asked));
        }
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let mine = if fast {
        let started = SYNC_STARTED.load(std::sync::atomic::Ordering::Relaxed);
        let (round, ask) = crate::heap_marks::round_after_started(rounds.0, started);
        if ask {
            rounds.0 = round;
            SYNC_ASKED.store(round, std::sync::atomic::Ordering::Release);
            drop(rounds);
            SYNC_ROUNDS.1.notify_all();
        }
        round
    } else {
        rounds.0 += 1;
        let mine = rounds.0;
        SYNC_ASKED.store(mine, std::sync::atomic::Ordering::Release);
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        mine
    };
    SyncedHeaps(Some(mine))
}

/// [`begin_sync_heaps`] for a submission that needs round `mark` (one that
/// began after what it reads was written, `crate::heap_marks`): asked for if
/// it has not been. 0: as [`begin_sync_heaps`]. Ported from
/// Belobug/VIctory-Belobug-AMD 673be0e and a609a2f.
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    use crate::heap_marks::{EARLY_ROUNDS, LATE_ROUNDS, STATS};
    if crate::heap_marks::indirect_heap_fast() {
        if SYNC_DONE.load(std::sync::atomic::Ordering::Acquire) >= mark {
            STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Keep `Some(mark)` (not `None`, which `sender.rs` maps to
            // `u64::MAX`) so `VICTORY_SPLIT_HEAP_SYNC=1` stays gated at `mark`
            // while this head submission is unsent; `Drop` / `wait_saying`
            // still exit lock-free via `SYNC_DONE >= mark`.
            return SyncedHeaps(Some(mark));
        }
        if SYNC_ASKED.load(std::sync::atomic::Ordering::Acquire) >= mark {
            STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return SyncedHeaps(Some(mark));
        }
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    if asked {
        SYNC_ASKED.store(rounds.0, std::sync::atomic::Ordering::Release);
    }
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        STATS[LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// The number of a round of the heaps' records that begins after this call,
/// asked for if none is waiting to begin (at the title's submit: the round
/// runs while the submission waits in the line). 0 if the records are not
/// synced by a thread of their own (or it has not started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    // Lock-free `SYNC_ASKED`/`SYNC_STARTED` reuse stays valid under
    // `VICTORY_SPLIT_HEAP_SYNC=1`; only the worker loop's `target` coalescing
    // needs to respect `SYNC_ALLOWED`.
    let fast = crate::heap_marks::indirect_heap_fast();
    if fast {
        // Dekker barrier with `SYNC_STARTED.store(..., SeqCst)` in the sync
        // worker: guarantees any title heap write before this call is visible
        // to the round `asked` returned here.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let asked = SYNC_ASKED.load(std::sync::atomic::Ordering::Acquire);
        let started = SYNC_STARTED.load(std::sync::atomic::Ordering::SeqCst);
        if asked > 0 && asked > started {
            return asked;
        }
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = if fast {
        let started = SYNC_STARTED.load(std::sync::atomic::Ordering::Relaxed);
        crate::heap_marks::round_after_started(rounds.0, started)
    } else {
        crate::heap_marks::round_after(rounds.0, rounds.1)
    };
    if ask {
        rounds.0 = round;
        SYNC_ASKED.store(round, std::sync::atomic::Ordering::Release);
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::heap_marks::STATS[crate::heap_marks::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// The number of the first round that begins after this call, not asked for
/// ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    if crate::heap_marks::indirect_heap_fast() {
        let started = SYNC_STARTED.load(std::sync::atomic::Ordering::Relaxed);
        crate::heap_marks::round_after_started(rounds.0, started).0
    } else {
        rounds.0 + 1
    }
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, (at as u64).saturating_add(len as u64));
    if crate::heap_marks::indirect_heap_fast() {
        let min = SHADER_HEAP_BOUNDS[0].load(std::sync::atomic::Ordering::Acquire);
        let max = SHADER_HEAP_BOUNDS[1].load(std::sync::atomic::Ordering::Acquire);
        if to <= min || from >= max {
            return false;
        }
    }
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        if crate::heap_marks::indirect_heap_fast()
            && SYNC_DONE.load(std::sync::atomic::Ordering::Acquire) >= mine
        {
            return;
        }
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            let _wall = crate::cpu_counts::wall::span("heap join");
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(windows)]
impl SyncedHeaps {
    /// As dropping it, for a caller that names a long wait in the log
    /// (`Host::send_published`, the thread that sends prepared submissions):
    /// `long` is called once, when the wait has lasted `after`, and the wait
    /// goes on. It has no end of its own, as the drop has none.
    pub(crate) fn wait_saying(mut self, after: std::time::Duration, long: impl FnOnce()) {
        let Some(mine) = self.0.take() else {
            return;
        };
        if crate::heap_marks::indirect_heap_fast()
            && SYNC_DONE.load(std::sync::atomic::Ordering::Acquire) >= mine
        {
            return;
        }
        let began = std::time::Instant::now();
        wait_round(&SYNC_ROUNDS, mine, after, long);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Waits until round `mine` of `rounds` (asked for, done) is done. `long` is
/// called once when that has lasted `after`, without the rounds' lock: the
/// thread that makes them takes it to say that one is done.
#[cfg(windows)]
fn wait_round(rounds: &(std::sync::Mutex<(u64, u64)>, std::sync::Condvar), mine: u64, after: std::time::Duration, long: impl FnOnce()) {
    let began = std::time::Instant::now();
    let mut long = Some(long);
    let mut now = rounds.0.lock().unwrap_or_else(|e| e.into_inner());
    while now.1 < mine {
        let _wall = crate::cpu_counts::wall::span("heap join");
        if long.is_none() {
            now = rounds.1.wait(now).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let left = after.saturating_sub(began.elapsed());
        if !left.is_zero() {
            now = rounds.1.wait_timeout(now, left).unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        drop(now);
        if let Some(long) = long.take() {
            long();
        }
        now = rounds.0.lock().unwrap_or_else(|e| e.into_inner());
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut short = 0u64;
    let mut already_live = 0u64;
    let mut empty_rounds = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let fast = crate::heap_marks::indirect_heap_fast();
    let par = heap_sync_par();
    let trim = heap_sync_trim() || fast;
    let (pages_a_job, records_a_job) = sync_jobs();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        if !heap.samplers() {
            host.drain_deferred_clears(crate::host::submissions().1);
        }
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        if par {
            let p = sync_heap_parallel(
                host,
                written,
                start,
                end,
                step,
                mirrored_count,
                heap.samplers(),
                frame,
                records_a_job,
            );
            pages += p.pages;
            views += p.views;
            bytes += p.bytes;
            looked += p.looked;
            short += p.short;
            already_live += p.already_live;
            empty_rounds += p.empty_rounds;
            tabled += p.tabled;
            mirrored += p.mirrored;
            later += p.later;
            for (dst, src) in kinds.iter_mut().zip(p.kinds) {
                *dst += src;
            }
            for (dst, src) in spent.iter_mut().zip(p.spent) {
                *dst += src;
            }
            continue;
        }
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let batch_on = host::queue_snapshot_active();
        if !fast || !before.is_empty() {
            let of_tables = if fast && before.len() <= records_a_job {
                let mut count = 0u64;
                let mut batch = batch_on.then(|| host::QueueFlusher::new(host));
                for &index in &before {
                    if host.copied_tabled(index, frame) {
                        count += 1;
                    } else if let Some(batch) = batch.as_mut() {
                        batch.mirror(index, start + u64::from(index) * step, false);
                    } else {
                        host.mirror(index, start + u64::from(index) * step, false);
                    }
                }
                count
            } else {
                let of_tables = std::sync::atomic::AtomicU64::new(0);
                crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
                    let mut batch = batch_on.then(|| host::QueueFlusher::new(host));
                    for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                        if host.copied_tabled(index, frame) {
                            of_tables.fetch_add(1, Relaxed);
                        } else if let Some(batch) = batch.as_mut() {
                            batch.mirror(index, start + u64::from(index) * step, false);
                        } else {
                            host.mirror(index, start + u64::from(index) * step, false);
                        }
                    }
                });
                of_tables.into_inner()
            };
            tabled += of_tables;
            mirrored += before.len() as u64 - of_tables;
            kinds[4] += before.len() as u64 - of_tables;
        }
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let began = std::time::Instant::now();
        let taken = if trim {
            let query_end = mirrored_query_end(start, end, step, mirrored_count);
            if query_end > start {
                written.take(start as usize, query_end as usize)
            } else {
                Vec::new()
            }
        } else {
            written.take(start as usize, end as usize)
        };
        spent[0] += since(began);
        let page_boundary = crate::flicker_diag::desc_page_boundary();
        let mut parts: Vec<(usize, usize)> = Vec::new();
        if page_boundary {
            // Whole records, each in one part only (FoxHound #504 / Darner 7a2c516).
            parts = sync_record_parts(taken, start as usize, step, mirrored_count);
            if crate::flicker_diag::on() {
                let straddling = parts
                    .iter()
                    .filter(|&&(a, b)| b > a && a / crate::watch::PAGE != (b - 1) / crate::watch::PAGE)
                    .count() as u64;
                crate::flicker_diag::note_desc_straddle(straddling);
            }
            if trim && parts.is_empty() {
                empty_rounds += 1;
                continue;
            }
        } else if trim {
            filter_mirrored_parts(taken, start, step, mirrored_count, &mut parts);
            if parts.is_empty() {
                empty_rounds += 1;
                continue;
            }
        } else {
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
                    page += crate::watch::PAGE;
                }
            }
        }
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        if trim {
            let jobs = parts.len().div_ceil(pages_a_job);
            let scan_chunk = |slice: &[(usize, usize)]| -> SyncPart {
                thread_local! {
                    static SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u32>, Vec<u64>)> =
                        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
                }
                let mut out = SyncPart::default();
                SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let (page_bytes, changed, bits) = &mut *guard;
                    for &(from, to) in slice {
                        let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                        if slots.is_empty() {
                            continue;
                        }
                        let (first, lead, to) = if page_boundary {
                            (slots.start, from, (start + slots.end * step) as usize)
                        } else {
                            // A record that straddles the range's ends is left
                            // to the range that holds its first byte.
                            let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                            if crate::flicker_diag::on() && first > slots.start {
                                crate::flicker_diag::note_desc_straddle(1);
                            }
                            (first, (start + first * step) as usize, to)
                        };
                        let records: &[u8] = if in_place {
                            let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                            if count == 0 {
                                continue;
                            }
                            changed.clear();
                            // SAFETY: title memory is read by a copy that fails where a page is not there.
                            let whole = unsafe {
                                copied.changes_in_place_fast(first as u32, lead as *const u8, count as usize, bits, changed)
                            };
                            out.pages += 1;
                            out.views += u64::from(crate::watch::guarded(from, to));
                            out.bytes += (to - from) as u64;
                            out.looked += count;
                            out.short += u64::from(!whole);
                            // SAFETY: this part's records alone, which nothing else writes meanwhile.
                            unsafe { copied.seen(first as u32, count as usize) }
                        } else {
                            page_bytes.resize(to - from, 0);
                            if !crate::host::read_into(from as *const u8, page_bytes) {
                                continue;
                            }
                            out.pages += 1;
                            out.views += u64::from(crate::watch::guarded(from, to));
                            out.bytes += (to - from) as u64;
                            let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                                continue;
                            };
                            let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                            out.looked += count;
                            changed.clear();
                            // SAFETY: disjoint ranges of the heap; only whole records are included.
                            unsafe { copied.changes(first as u32, &records[..(count * step) as usize], changed) };
                            records
                        };
                        for &index in changed.iter() {
                            let at = (u64::from(index) - first) as usize * step as usize;
                            let (w0, w1, w2) = if at + 12 <= records.len() {
                                let b = &records[at..at + 12];
                                (
                                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                                    u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                                    u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                                )
                            } else {
                                let word = |w: usize| {
                                    records
                                        .get(at + 4 * w..at + 4 * w + 4)
                                        .and_then(|b| b.try_into().ok())
                                        .map_or(0, u32::from_le_bytes)
                                };
                                (word(0), word(1), word(2))
                            };
                            if !samplers && w0 == VIEW_TAG {
                                if host.copied_tabled(index, frame) {
                                    out.tabled += 1;
                                    continue;
                                }
                                if matches!(w2 >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                                    out.wait.push(index);
                                    continue;
                                }
                                if host.quick_shows_live(index, w1, w2) {
                                    out.already_live += 1;
                                    continue;
                                }
                                out.make.push(index);
                                out.kinds[if w2 >> KIND_SHIFT == 0 { 1 } else { 2 }] += 1;
                                continue;
                            }
                            if samplers && w0 == VIEW_TAG && host.quick_shows_live(index, w1, w2) {
                                out.already_live += 1;
                                continue;
                            }
                            if w0 != VIEW_TAG
                                && host.shows_none(index)
                                && (!desc_slot_fast() || !host.texture_slot_queued(index))
                            {
                                out.nothing += 1;
                                continue;
                            }
                            out.make.push(index);
                            out.kinds[if samplers { 3 } else { 0 }] += 1;
                        }
                    }
                });
                out
            };
            let mut part = if fast && jobs <= 1 {
                scan_chunk(&parts)
            } else {
                let total = std::sync::Mutex::new(SyncPart::default());
                crate::land::each_view(true, jobs, &|n| {
                    let mut out = scan_chunk(parts.chunks(pages_a_job).nth(n).unwrap_or_default());
                    let mut acc = total.lock().unwrap_or_else(|e| e.into_inner());
                    acc.pages += out.pages;
                    acc.views += out.views;
                    acc.bytes += out.bytes;
                    acc.looked += out.looked;
                    acc.tabled += out.tabled;
                    acc.nothing += out.nothing;
                    acc.short += out.short;
                    acc.already_live += out.already_live;
                    acc.make.append(&mut out.make);
                    acc.wait.append(&mut out.wait);
                    for (dst, src) in acc.kinds.iter_mut().zip(out.kinds) {
                        *dst += src;
                    }
                });
                total.into_inner().unwrap_or_else(|e| e.into_inner())
            };
            drop(copied);
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            already_live += part.already_live;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        } else {
            let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
            crate::land::each_view(true, found.len(), &|n| {
                let mut out = SyncPart::default();
                let mut page_bytes: Vec<u8> = Vec::new();
                let mut changed: Vec<u32> = Vec::new();
                let mut bits: Vec<u64> = Vec::new();
                for &(from, to) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                    if slots.is_empty() {
                        continue;
                    }
                    let (first, lead, to) = if page_boundary {
                        (slots.start, from, (start + slots.end * step) as usize)
                    } else {
                        // A record that straddles the range's ends is left
                        // to the range that holds its first byte.
                        let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                        if crate::flicker_diag::on() && first > slots.start {
                            crate::flicker_diag::note_desc_straddle(1);
                        }
                        (first, (start + first * step) as usize, to)
                    };
                    let records: &[u8] = if in_place {
                        // Read where they are, each record once, and compared
                        // as it is read (`host::Copied::changes_in_place`).
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        changed.clear();
                        // SAFETY: as below; title memory is read by a copy that
                        // fails where a page is not there.
                        let whole =
                            unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                        out.bytes += (to - from) as u64;
                        out.looked += count;
                        out.short += u64::from(!whole);
                        // What was read of the changed records is in the records
                        // last seen now.
                        // SAFETY: this part's records alone, which nothing else
                        // writes meanwhile.
                        unsafe { copied.seen(first as u32, count as usize) }
                    } else {
                        // The page's records are read through the kernel, into a
                        // copy: a page the title unmaps meanwhile fails the read
                        // where 2,048 reads in place would fault.
                        page_bytes.resize(to - from, 0);
                        if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                            continue;
                        }
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                        out.bytes += (to - from) as u64;
                        let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                            continue;
                        };
                        let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                        out.looked += count;
                        // Only the records that are not the ones last seen
                        // there (`host::Copied::changes`).
                        changed.clear();
                        // SAFETY: the parts are ranges of the heap apart from one
                        // another, and only records that lie whole in one are its.
                        unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                        records
                    };
                    for &index in &changed {
                        let at = (u64::from(index) - first) as usize * step as usize;
                        let word = |n: usize| {
                            records
                                .get(at + 4 * n..at + 4 * n + 4)
                                .and_then(|b| b.try_into().ok())
                                .map_or(0, u32::from_le_bytes)
                        };
                        if !samplers && word(0) == VIEW_TAG {
                            // A draw's own table: the draw makes what it
                            // reads of it (`draw.rs` `tables`).
                            if host.copied_tabled(index, frame) {
                                out.tabled += 1;
                                continue;
                            }
                            // Buffer views and placed textures get no host
                            // slot from this anyway, they wait for a draw
                            // or a pass: noted some frames on, unless a
                            // draw's table turns out to hold them.
                            if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                                out.wait.push(index);
                                continue;
                            }
                        }
                        // No view, in a slot that shows none: nothing to make or
                        // unmake (32,000 of 41,000 a frame on the water, run
                        // b2-water). Under `VICTORY_DESC_SLOT_FAST=1`, still let
                        // a queued slot through so dead zeroed slots leave the
                        // texture queue before `heap_textures` visits them.
                        if word(0) != VIEW_TAG
                            && host.shows_none(index)
                            && (!desc_slot_fast() || !host.texture_slot_queued(index))
                        {
                            out.nothing += 1;
                            continue;
                        }
                        out.make.push(index);
                        out.kinds[if samplers {
                            3
                        } else if word(0) != VIEW_TAG {
                            0
                        } else if word(2) >> KIND_SHIFT == 0 {
                            1
                        } else {
                            2
                        }] += 1;
                    }
                }
                *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
            });
            drop(copied);
            for part in found {
                let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
                pages += part.pages;
                views += part.views;
                bytes += part.bytes;
                looked += part.looked;
                short += part.short;
                tabled += part.tabled;
                kinds[0] += part.nothing;
                later += part.wait.len() as u64;
                mirrored += part.make.len() as u64;
                wait.append(&mut part.wait);
                make.append(&mut part.make);
                for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                    *kind += n;
                }
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        if !trim || !make.is_empty() {
            if fast && make.len() <= records_a_job {
                let mut batch = batch_on.then(|| host::QueueFlusher::new(host));
                for &index in &make {
                    if let Some(batch) = batch.as_mut() {
                        batch.mirror(index, start + u64::from(index) * step, false);
                    } else {
                        host.mirror(index, start + u64::from(index) * step, false);
                    }
                }
            } else {
                crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
                    let mut batch = batch_on.then(|| host::QueueFlusher::new(host));
                    for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                        if let Some(batch) = batch.as_mut() {
                            batch.mirror(index, start + u64::from(index) * step, false);
                        } else {
                            host.mirror(index, start + u64::from(index) * step, false);
                        }
                    }
                });
            }
        }
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
    if trim || par {
        SYNC_TRIMMED[0].fetch_add(already_live, Relaxed);
        SYNC_TRIMMED[1].fetch_add(empty_rounds, Relaxed);
    }
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The parts of a heap to look at for the written byte ranges `taken`: the
/// records (of `step` bytes from `start`, the first `count`) any of them
/// touches, each in exactly one part. A part is a run of whole records within
/// one watch page, or a single record that crosses a page boundary, so that a
/// failed read of one page cannot hide the records of its neighbour.
/// Hand-ported from FoxHound #504 / Darner `7a2c516` (`Walking Sim Game`, GPL-3.0).
#[cfg(windows)]
fn sync_record_parts(mut taken: Vec<(usize, usize)>, start: usize, step: u64, count: u32) -> Vec<(usize, usize)> {
    if !taken.is_sorted_by_key(|part| part.0) {
        taken.sort_unstable();
    }
    let mut parts = Vec::new();
    let mut next = 0;
    for (from, to) in taken {
        if from >= to {
            continue;
        }
        let slots = changed_slots(from, to, start, step, count);
        let mut index = slots.start.max(next);
        while index < slots.end {
            let at = start + (index * step) as usize;
            let left = crate::watch::PAGE - at % crate::watch::PAGE;
            let n = (left as u64 / step).max(1).min(slots.end - index);
            parts.push((at, at + (n * step) as usize));
            index += n;
        }
        next = next.max(slots.end);
    }
    parts
}

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=1`; off by default: into a copy of the page
/// first, through the kernel, then compared, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD 15ab94e (measured there: the copy
/// and the compare were each a pass over all of the page, 7.4 and 5.3 ms a
/// frame of the six threads for 35 MB, run heapsync-ab1; on by default there
/// since 8822ed4). Here the round's "reading and comparing" was 2.6-3.1 ms a
/// frame (release run 233354), and the submitting thread waits for the
/// round. A page the title unmaps meanwhile fails where the copy failed; the
/// records before the place are taken as they were read.
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_some_and(|v| v != "0"))
}

/// Whether [`sync_heaps`] trims work that cannot affect mirrored host slots
/// (`VICTORY_HEAP_SYNC_TRIM=1`; off when unset: today's path untouched):
/// 1. Clamps `written.take` to the mirrored prefix `[start, mirrored_query_end)`
///    so capped heaps do not guard/re-protect/scan unmirrored tail pages.
/// 2. Uses the 4-record AVX2 scanner (`safecopy::changed_fast`), reusable
///    thread-local scratch, and a single fold lock instead of per-chunk mutexes.
/// 3. Skips already-mirrored live slots (`HostHeap::quick_shows_live`) before
///    enqueueing `make`.
#[cfg(windows)]
fn heap_sync_trim() -> bool {
    crate::asked_for!("VICTORY_HEAP_SYNC_TRIM")
}

/// With [`heap_sync_trim`], since the last frame line: changed records already
/// mirrored and live (skipped without `make`), and rounds with zero mirrored
/// pages dirty.
#[cfg(windows)]
static SYNC_TRIMMED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether [`sync_heaps`] runs its full multicore pipeline
/// (`VICTORY_HEAP_SYNC_PAR=1`; off when unset: today's path untouched):
/// 1. Uses a core-scaled lock-free work-stealing pool ([`SyncPool`]: half the
///    machine's hardware threads, clamped to 6..=16, never below 6 on >= 6-core
///    CPUs).
/// 2. Partitions the mirrored prefix `[start, mirrored_query_end)` along 1 MiB
///    guard-shard boundaries and runs `written.take` (asking), 4x AVX2 record
///    comparison, inline `host.mirror` (up to [`INLINE_MIRROR_CAP`] per stripe),
///    and `copied_before` in a single fused parallel wave.
/// 3. Spills any burst > [`INLINE_MIRROR_CAP`] per stripe to a parallel fan-out
///    pass so no single stripe can serialize the round.
#[cfg(windows)]
fn heap_sync_par() -> bool {
    crate::asked_for!("VICTORY_HEAP_SYNC_PAR")
}

/// With [`heap_sync_par`], since the last frame line: stripe partitions run,
/// slots mirrored inline inside the fused wave, and burst slots fanned out.
#[cfg(windows)]
static SYNC_PAR_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Maximum slots mirrored inline inside a stripe job before spilling the rest
/// of that stripe's burst to a parallel overflow pass.
#[cfg(windows)]
const INLINE_MIRROR_CAP: usize = 32;

/// Guard-shard stripe size (1 MiB = 16 x 64 KiB `watch::PAGE`s), matching
/// `watch.rs` `GUARD_SHARDS` (64 stripes before wrap).
#[cfg(windows)]
const SYNC_STRIPE_BYTES: u64 = 16 * crate::watch::PAGE as u64;

/// Core-scaled worker count for [`SyncPool`]: half the hardware threads,
/// clamped to `6..=16` (so >= 6-core / 12-thread CPUs never drop below today's
/// 6 workers, 8c/16t gets 8, 12c/24t gets 12, 16c/32t gets 16), never exceeding
/// `hw.max(1)` on smaller machines.
#[cfg(windows)]
fn sync_pool_threads(hw: usize) -> usize {
    (hw / 2).clamp(6, 16).min(hw.max(1))
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct SyncWork(*const (dyn Fn(usize) + Sync));

// SAFETY: closure is `Sync` and `SyncPool::each` waits for `active == 0`
// after clearing `work` before returning.
#[cfg(windows)]
unsafe impl Send for SyncWork {}

#[cfg(windows)]
struct SyncPoolState {
    work: Option<SyncWork>,
    epoch: u64,
    active: usize,
    panicked: bool,
    stop: bool,
}

#[cfg(windows)]
struct SyncPoolInner {
    next: std::sync::atomic::AtomicUsize,
    count: std::sync::atomic::AtomicUsize,
    state: std::sync::Mutex<SyncPoolState>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    turn: std::sync::Mutex<()>,
    threads: usize,
}

/// Lock-free work-stealing thread pool for [`sync_heap_parallel`]. Workers
/// claim work items with `AtomicUsize::fetch_add(1)` and take the state lock
/// only once at batch start and once at batch end.
#[cfg(windows)]
struct SyncPool {
    inner: std::sync::Arc<SyncPoolInner>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
impl SyncPool {
    fn new(name: &'static str, threads: usize, pin_helpers: bool) -> Self {
        let threads = threads.max(1);
        let inner = std::sync::Arc::new(SyncPoolInner {
            next: std::sync::atomic::AtomicUsize::new(0),
            count: std::sync::atomic::AtomicUsize::new(0),
            state: std::sync::Mutex::new(SyncPoolState {
                work: None,
                epoch: 0,
                active: 0,
                panicked: false,
                stop: false,
            }),
            more: std::sync::Condvar::new(),
            idle: std::sync::Condvar::new(),
            turn: std::sync::Mutex::new(()),
            threads,
        });
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        for i in 1..threads {
            let shared = std::sync::Arc::clone(&inner);
            if let Ok(h) = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if pin_helpers {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                shared.help(pin_helpers);
            }) {
                handles.push(h);
            }
        }
        Self { inner, handles }
    }

    fn threads(&self) -> usize {
        self.inner.threads
    }

    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        if count < 2 || self.inner.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _turn = self.inner.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `work` is cleared and all helpers exit before `each` returns.
        let work = SyncWork(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        self.inner.next.store(0, Relaxed);
        self.inner.count.store(count, Release);
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.work = Some(work);
            state.epoch += 1;
            state.panicked = false;
        }
        let wake = (count - 1).min(self.inner.threads - 1);
        if wake >= self.inner.threads - 1 {
            self.inner.more.notify_all();
        } else {
            for _ in 0..wake {
                self.inner.more.notify_one();
            }
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.inner.next.fetch_add(1, Relaxed);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.work = None;
        while state.active > 0 {
            state = self.inner.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a heap-sync parallel job panicked");
        let _ = Acquire;
    }
}

#[cfg(windows)]
impl SyncPoolInner {
    fn help(&self, keep_priority: bool) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let mut priority = crate::cores::Priority::new();
        let mut seen_epoch = 0u64;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            while state.epoch == seen_epoch && !state.stop {
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            if state.stop && state.epoch == seen_epoch {
                break;
            }
            seen_epoch = state.epoch;
            let Some(work) = state.work else {
                continue;
            };
            state.active += 1;
            drop(state);
            let count = self.count.load(Acquire);
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loop {
                    let i = self.next.fetch_add(1, Relaxed);
                    if i >= count {
                        break;
                    }
                    // SAFETY: `active` prevents caller from returning until decremented.
                    unsafe { (*work.0)(i) };
                }
            }));
            if keep_priority {
                priority.keep();
            }
            state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active -= 1;
            state.panicked |= ran.is_err();
            if state.active == 0 {
                self.idle.notify_all();
            }
        }
    }
}

#[cfg(windows)]
impl Drop for SyncPool {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
        }
        self.inner.more.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(windows)]
fn sync_pool() -> &'static SyncPool {
    static POOL: std::sync::OnceLock<SyncPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let hw = std::thread::available_parallelism().map_or(12, usize::from);
        let default = sync_pool_threads(hw);
        let threads = std::env::var("VICTORY_VIEW_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(default)
            .clamp(1, 16);
        SyncPool::new("victory-sync-mt", threads, true)
    })
}

/// Partitions `[start, mirrored_query_end(start, end, step, mirrored_count))`
/// into disjoint, 1 MiB (`SYNC_STRIPE_BYTES`) stripe-aligned sub-ranges so
/// concurrent `Tracked::take` calls hit disjoint guard shards and every 64 KiB
/// page lies wholly within one partition.
#[cfg(windows)]
fn stripe_partitions(start: u64, end: u64, step: u64, mirrored_count: u32, workers: usize) -> Vec<(usize, usize)> {
    let query_end = mirrored_query_end(start, end, step, mirrored_count);
    if query_end <= start {
        return Vec::new();
    }
    let first_stripe = start / SYNC_STRIPE_BYTES;
    let last_stripe = query_end.div_ceil(SYNC_STRIPE_BYTES);
    let total_stripes = (last_stripe - first_stripe) as usize;
    if total_stripes <= 1 || workers <= 1 {
        return vec![(start as usize, query_end as usize)];
    }
    let target = (workers * 3).max(1);
    let stripes_per = total_stripes.div_ceil(target).max(1) as u64;
    let mut out = Vec::with_capacity(total_stripes.div_ceil(stripes_per as usize));
    let mut cur = start;
    let mut stripe = first_stripe;
    while cur < query_end {
        stripe = (stripe + stripes_per).min(last_stripe);
        let next = (stripe * SYNC_STRIPE_BYTES).min(query_end);
        if next > cur {
            out.push((cur as usize, next as usize));
            cur = next;
        }
    }
    out
}

#[cfg(windows)]
#[derive(Default)]
struct ParHeapOut {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    short: u64,
    already_live: u64,
    empty_rounds: u64,
    tabled: u64,
    mirrored: u64,
    later: u64,
    kinds: [u64; 5],
    spent: [u64; 3],
}

#[cfg(windows)]
#[derive(Default)]
struct ParFold {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    short: u64,
    already_live: u64,
    tabled: u64,
    nothing: u64,
    inline_mirrored: u64,
    before_tabled: u64,
    before_mirrored: u64,
    kinds: [u64; 5],
    stage_ns: [u64; 3],
    wait: Vec<u32>,
    overflow: Vec<u32>,
}

/// Fused multicore heap sync for one heap (`VICTORY_HEAP_SYNC_PAR=1`):
/// overlaps `copied_before`, stripe-partitioned `written.take`, 4x AVX2 record
/// diff, and inline `host.mirror` inside one lock-free work-stealing wave.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn sync_heap_parallel(
    host: &host::HostHeap,
    written: &crate::watch::Tracked,
    start: u64,
    end: u64,
    step: u64,
    mirrored_count: u32,
    samplers: bool,
    frame: u64,
    records_a_job: usize,
) -> ParHeapOut {
    use std::sync::atomic::Ordering::Relaxed;
    let pool = sync_pool();
    let before = host.copied_before(frame);
    let before_jobs = before.len().div_ceil(records_a_job);
    let partitions = stripe_partitions(start, end, step, mirrored_count, pool.threads());
    let total_jobs = before_jobs + partitions.len();
    if total_jobs == 0 {
        return ParHeapOut { empty_rounds: 1, ..Default::default() };
    }
    let wave_began = std::time::Instant::now();
    let copied = (!partitions.is_empty()).then(|| host.copied_begin(step as usize));
    let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
    let total = std::sync::Mutex::new(ParFold::default());
    pool.each(total_jobs, &|job| {
        if job < before_jobs {
            let t0 = std::time::Instant::now();
            let chunk = before.chunks(records_a_job).nth(job).unwrap_or_default();
            let mut of_tables = 0u64;
            for &index in chunk {
                if host.copied_tabled(index, frame) {
                    of_tables += 1;
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
            let make_ns = t0.elapsed().as_nanos() as u64;
            let mut acc = total.lock().unwrap_or_else(|e| e.into_inner());
            acc.before_tabled += of_tables;
            acc.before_mirrored += chunk.len() as u64 - of_tables;
            acc.stage_ns[2] += make_ns;
            return;
        }
        let (sub_from, sub_to) = partitions[job - before_jobs];
        let t_ask = std::time::Instant::now();
        let taken = written.take(sub_from, sub_to);
        let ask_ns = t_ask.elapsed().as_nanos() as u64;
        if taken.is_empty() {
            let mut acc = total.lock().unwrap_or_else(|e| e.into_inner());
            acc.stage_ns[0] += ask_ns;
            return;
        }
        let copied = copied.as_ref().expect("copied held when partitions non-empty");
        thread_local! {
            static PAR_SCRATCH: std::cell::RefCell<(Vec<(usize, usize)>, Vec<u8>, Vec<u32>, Vec<u64>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
        }
        let mut out = ParFold::default();
        out.stage_ns[0] = ask_ns;
        let mut inline_done = 0usize;
        PAR_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (local_parts, page_bytes, changed, bits) = &mut *guard;
            local_parts.clear();
            filter_mirrored_parts(taken, start, step, mirrored_count, local_parts);
            for &(from, to) in local_parts.iter() {
                let t_cmp = std::time::Instant::now();
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    if count == 0 {
                        continue;
                    }
                    changed.clear();
                    // SAFETY: title memory is read by a copy that fails where a page is not there.
                    let whole = unsafe {
                        copied.changes_in_place_fast(first as u32, lead as *const u8, count as usize, bits, changed)
                    };
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // SAFETY: disjoint stripe owned exclusively by this job.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, page_bytes) {
                        continue;
                    }
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    changed.clear();
                    // SAFETY: disjoint stripe owned exclusively by this job.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], changed) };
                    records
                };
                out.stage_ns[1] += t_cmp.elapsed().as_nanos() as u64;
                for &index in changed.iter() {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |w: usize| {
                        records
                            .get(at + 4 * w..at + 4 * w + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    let w0 = word(0);
                    let kind_idx = if !samplers && w0 == VIEW_TAG {
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        let w2 = word(2);
                        if matches!(w2 >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                        if host.quick_shows_live(index, word(1), w2) {
                            out.already_live += 1;
                            continue;
                        }
                        if w2 >> KIND_SHIFT == 0 { 1 } else { 2 }
                    } else if samplers && w0 == VIEW_TAG {
                        if host.quick_shows_live(index, word(1), word(2)) {
                            out.already_live += 1;
                            continue;
                        }
                        3
                    } else {
                        if host.shows_none(index) {
                            out.nothing += 1;
                            continue;
                        }
                        if samplers { 3 } else { 0 }
                    };
                    out.kinds[kind_idx] += 1;
                    if inline_done < INLINE_MIRROR_CAP {
                        let t_mk = std::time::Instant::now();
                        host.mirror(index, start + u64::from(index) * step, false);
                        out.stage_ns[2] += t_mk.elapsed().as_nanos() as u64;
                        out.inline_mirrored += 1;
                        inline_done += 1;
                    } else {
                        out.overflow.push(index);
                    }
                }
            }
        });
        let mut acc = total.lock().unwrap_or_else(|e| e.into_inner());
        acc.pages += out.pages;
        acc.views += out.views;
        acc.bytes += out.bytes;
        acc.looked += out.looked;
        acc.short += out.short;
        acc.already_live += out.already_live;
        acc.tabled += out.tabled;
        acc.nothing += out.nothing;
        acc.inline_mirrored += out.inline_mirrored;
        for (dst, src) in acc.kinds.iter_mut().zip(out.kinds) {
            *dst += src;
        }
        for (dst, src) in acc.stage_ns.iter_mut().zip(out.stage_ns) {
            *dst += src;
        }
        acc.wait.append(&mut out.wait);
        acc.overflow.append(&mut out.overflow);
    });
    drop(copied);
    let wave_ns = wave_began.elapsed().as_nanos() as u64;
    let fold = total.into_inner().unwrap_or_else(|e| e.into_inner());
    let overflow_count = fold.overflow.len() as u64;
    let overflow_began = std::time::Instant::now();
    if !fold.overflow.is_empty() {
        let jobs = fold.overflow.len().div_ceil(records_a_job);
        pool.each(jobs, &|n| {
            for &index in fold.overflow.chunks(records_a_job).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
    }
    let overflow_ns = overflow_began.elapsed().as_nanos() as u64;
    let later = fold.wait.len() as u64;
    if !fold.wait.is_empty() {
        host.copied_wait(frame, fold.wait);
    }
    SYNC_PAR_STATS[0].fetch_add(partitions.len() as u64, Relaxed);
    SYNC_PAR_STATS[1].fetch_add(fold.inline_mirrored, Relaxed);
    SYNC_PAR_STATS[2].fetch_add(overflow_count, Relaxed);
    // Attribute wave wall time proportionally across asking / compare / make.
    let sum_ns = fold.stage_ns[0] + fold.stage_ns[1] + fold.stage_ns[2];
    let spent = if sum_ns > 0 {
        let ask = (u128::from(wave_ns) * u128::from(fold.stage_ns[0]) / u128::from(sum_ns)) as u64;
        let cmp = (u128::from(wave_ns) * u128::from(fold.stage_ns[1]) / u128::from(sum_ns)) as u64;
        let mk = wave_ns.saturating_sub(ask + cmp) + overflow_ns;
        [ask, cmp, mk]
    } else {
        [wave_ns, 0, overflow_ns]
    };
    let mut kinds = fold.kinds;
    kinds[0] += fold.nothing;
    kinds[4] += fold.before_mirrored;
    ParHeapOut {
        pages: fold.pages,
        views: fold.views,
        bytes: fold.bytes,
        looked: fold.looked,
        short: fold.short,
        already_live: fold.already_live,
        empty_rounds: u64::from(fold.pages == 0),
        tabled: fold.tabled + fold.before_tabled,
        mirrored: fold.inline_mirrored + overflow_count + fold.before_mirrored,
        later,
        kinds,
        spent,
    }
}

/// Upper byte bound for `written.take` covering every mirrored slot in
/// `0..mirrored_count`, rounded up to the end of the 64 KiB `watch::PAGE`
/// containing the last mirrored slot so `Tracked::take` marks that boundary
/// page as seen instead of leaving it permanently dirty.
#[cfg(windows)]
fn mirrored_query_end(start: u64, end: u64, step: u64, mirrored_count: u32) -> u64 {
    if mirrored_count == 0 {
        return start;
    }
    let Some(mirrored_bytes) = u64::from(mirrored_count).checked_mul(step) else {
        return end;
    };
    let Some(mirrored_end) = start.checked_add(mirrored_bytes) else {
        return end;
    };
    let page = crate::watch::PAGE as u64;
    mirrored_end.checked_next_multiple_of(page).unwrap_or(end).min(end)
}

/// Splits `taken` byte ranges into 64 KiB `watch::PAGE` pieces clamped to
/// `[start, start + mirrored_count * step)`, dropping any piece strictly past
/// the last mirrored slot.
#[cfg(windows)]
fn filter_mirrored_parts(
    taken: Vec<(usize, usize)>,
    start: u64,
    step: u64,
    mirrored_count: u32,
    parts: &mut Vec<(usize, usize)>,
) {
    let Some(mirrored_bytes) = u64::from(mirrored_count).checked_mul(step) else {
        return;
    };
    let Some(mirrored_end) = start.checked_add(mirrored_bytes) else {
        return;
    };
    let mirrored_end = mirrored_end as usize;
    for (range_from, range_end) in taken {
        let range_end = range_end.min(mirrored_end);
        if range_from >= range_end {
            continue;
        }
        let mut page = range_from & !(crate::watch::PAGE - 1);
        while page < range_end {
            parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
            page += crate::watch::PAGE;
        }
    }
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
    /// Changed records already mirrored and live ([`heap_sync_trim`]).
    already_live: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// With `VICTORY_SYNC_FINE=1`: pages and records [`sync_heaps`] gives a thread
/// at a time.
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;
#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// off by default: [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7: a round for a submission
/// finds a dozen pages or so; by eight a job that was two jobs, on two of the
/// six threads, while the submission waited for the round (2 to 3.4 ms at a
/// time, their run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(fine) = crate::ab::pick("VICTORY_SYNC_FINE") {
        return if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0")) {
        (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE)
    } else {
        (SYNC_PAGES, SYNC_AT_A_TIME)
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    if host::twin_clear() || crate::cpu_counts::enabled() {
        let [copied, prevented] = host::LIST_TWIN_COPIES.each_ref()
            .map(|v| v.swap(0, std::sync::atomic::Ordering::Relaxed));
        tracing::info!(unwritten_twins = copied, prevented, "listed raw twin copies this interval");
    }
    let [twins, unaligned, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let list_moved = host::LIST_TWINS_MOVED.swap(0, std::sync::atomic::Ordering::Relaxed);
    if twins > 0 || list_moved > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null), {:.1} list twins moved",
            twins as f64 / frames,
            unaligned as f64 / frames,
            lost as f64 / frames,
            list_moved as f64 / frames
        );
    }
    let [primary, fallback] = [0, 1].map(|i| host::LIST_PRIMARY[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if primary > 0 || fallback > 0 {
        tracing::info!(
            "unaligned primary SRVs per frame (VICTORY_LIST_PRIMARY_MOVED): {:.1} moved, {:.1} layout fallbacks",
            primary as f64 / frames, fallback as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let trimmed = [0, 1].map(|i| SYNC_TRIMMED[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let par_stats = [0, 1, 2].map(|i| SYNC_PAR_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if quick[0] > 0.0 || sync_jobs().0 == SYNC_PAGES_FINE {
        tracing::info!(
            "writes of view slots per frame (VICTORY_SPANS_QUICK=1): {:.0} leaving the placed views' spans alone, {:.0} under \
             their lock; the heaps' records in jobs of {} pages (VICTORY_SYNC_FINE)",
            quick[0],
            quick[1],
            sync_jobs().0
        );
    }
    if pages == 0 {
        return;
    }
    if heap_sync_par() {
        tracing::info!(
            "the heaps' records in parallel (VICTORY_HEAP_SYNC_PAR=1, {} threads): per frame {:.1} stripe jobs, {:.1} mirrored inline, {:.1} overflowed, {:.1} already-mirrored live skipped, {:.1} empty rounds",
            sync_pool().threads(),
            par_stats[0],
            par_stats[1],
            par_stats[2],
            trimmed[0],
            trimmed[1]
        );
    } else if heap_sync_trim() {
        tracing::info!(
            "the heaps' records trimmed to mirrored slots (VICTORY_HEAP_SYNC_TRIM=1): per frame {:.1} already-mirrored live records skipped, {:.1} empty rounds",
            trimmed[0],
            trimmed[1]
        );
    }
    if sync_in_place() {
        tracing::info!(
            "the heaps' records read where they are (VICTORY_SYNC_IN_PLACE=1): {:.1} pages per frame, {short} of them not all \
             there since the last line",
            pages as f64 / frames
        );
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that host heap instance (`id`) still exists.
/// `retire_resources`: the host recording that named the slots cannot run
/// again, so with [`let_go_dynamic`] the resources the slots keep are
/// retired now, not when the slots are made again.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32, retire_resources: bool) {
    let retire_resources = retire_resources && let_go_dynamic();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n, retire_resources);
    }
}

/// `VICTORY_DYNAMIC_LET_GO=1`: a dynamic descriptor slot given back by a
/// recording that cannot run again (the list reset or dropped, or its
/// detached submission landed) lets go of the texture or buffer it kept, to
/// the retirement queue ([`crate::host::retire_resources`]), instead of
/// pinning it on the card until the slot is made again. Off by default:
/// then a freed slot keeps its resource until reuse, as before. Port of
/// upstream e164ff4f (no measurement given there). Safe to flip mid-run
/// (`VICTORY_AB`): off leaves owners to the next make, which retires them
/// the same way.
#[cfg(windows)]
fn let_go_dynamic() -> bool {
    crate::asked_for!("VICTORY_DYNAMIC_LET_GO")
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// [`constant_slot`] for each of `slots` (title heap, slot, card address,
/// bytes), all views of `buffer`: the heaps looked up under one hold of
/// their lock, and what the slots showed before retired together
/// ([`crate::host::retire_resources`]).
#[cfg(windows)]
pub(crate) fn constant_slots(
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    slots: impl Iterator<Item = (usize, u32, u64, u32)>,
) {
    let mut retired = Vec::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        // (Most come from one heap: the last found is asked first.)
        let mut last: Option<(usize, Option<&host::HostHeap>)> = None;
        for (heap, index, gpu, size) in slots {
            let found = match last {
                Some((at, found)) if at == heap => found,
                _ => {
                    let found = if heaps.iter().any(|&(_, _, h)| h == heap) {
                        // SAFETY: registered heaps are live (removed when
                        // dropped, under the lock held here).
                        unsafe { &*(heap as *const Heap) }.host.get().and_then(Option::as_ref)
                    } else {
                        None
                    };
                    last = Some((heap, found));
                    found
                }
            };
            if let Some(host) = found {
                host.constant_at_into(index, buffer, gpu, size, Some(&mut retired));
            }
        }
    }
    crate::host::retire_resources(retired);
}

/// Hardware ray tracing: points the shader-visible heaps' slots that view the
/// console structure at `console_va` at the host structure `host_va`, just
/// built or made again elsewhere ([`host::HostHeap::refresh_tlas`]). (Ported
/// from Darner `f3840d7` / Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0; original
/// by dakisback2 ecc49d5b.)
#[cfg(windows)]
pub(crate) fn refresh_tlas_views(
    console_va: u64,
    host_va: u64,
    kept: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the write lock on `SHADER_HEAPS`.
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            host.refresh_tlas(console_va, host_va, kept);
        }
    }
}

/// [`constant_slots`] under `VICTORY_SUBMIT_HOTPATH_V2=1`: passes precomputed
/// `buffer_gpu` (eliminating per-slot `GetGPUVirtualAddress` COM calls) and
/// brackets the worker batch in [`host::KeepRefScope`] so `VICTORY_KEEP_REF_LOCAL=1`
/// deduplicates COM `AddRef`/shard locks to a single flush per worker instead
/// of locking `DynamicRefTable` twice per slot.
#[cfg(windows)]
pub(crate) fn constant_slots_v2(
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    buffer_gpu: u64,
    slots: impl Iterator<Item = (usize, u32, u64, u32)>,
) {
    let local = host::keep_ref_local_on();
    let _keep_scope = host::KeepRefScope::enter();
    let mut retired = Vec::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut last: Option<(usize, Option<&host::HostHeap>)> = None;
        for (heap, index, gpu, size) in slots {
            let found = match last {
                Some((at, found)) if at == heap => found,
                _ => {
                    let found = if heaps.iter().any(|&(_, _, h)| h == heap) {
                        // SAFETY: registered heaps are live (removed when
                        // dropped, under the lock held here).
                        unsafe { &*(heap as *const Heap) }.host.get().and_then(Option::as_ref)
                    } else {
                        None
                    };
                    last = Some((heap, found));
                    found
                }
            };
            if let Some(host) = found {
                let sink = (!local).then_some(&mut retired);
                host.constant_at_with_gpu(index, buffer, Some(buffer_gpu), gpu, size, sink);
            }
        }
    }
    if !retired.is_empty() {
        crate::host::retire_resources(retired);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        refresh_shader_heap_bounds(&heaps);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    ownerless: std::collections::VecDeque<(u32, u32)>,
}

const VIEW_STRIPES: usize = 32;

#[repr(align(64))]
struct AlignedRwLock(std::sync::RwLock<()>);

impl AlignedRwLock {
    const fn new() -> Self {
        Self(std::sync::RwLock::new(()))
    }
}

/// Reader-striped `RwLock` eliminating cross-core SRWLOCK cache-line bouncing
/// when 12+ `victory-list-*` threads concurrently read `VIEWS` under
/// `VICTORY_LIST_FAST_V2=1`. When `striped` is `false` (default when unset),
/// both readers and writers use `legacy` directly.
struct StripedRwLock<T> {
    legacy: std::sync::RwLock<()>,
    write_gate: std::sync::Mutex<()>,
    stripes: [AlignedRwLock; VIEW_STRIPES],
    data: std::cell::UnsafeCell<T>,
}

// SAFETY: Shared `&T` requires holding either `legacy.read()` or a stripe's
// `read()`. Exclusive `&mut T` requires holding `write_gate` + `legacy.write()`
// + all 32 stripe write locks (or `legacy.write()` alone when unstriped in
// production, where `list_fast_v2()` is fixed for the lifetime of the process).
unsafe impl<T: Send> Send for StripedRwLock<T> {}
unsafe impl<T: Send + Sync> Sync for StripedRwLock<T> {}

struct StripedReadGuard<'a, T> {
    lock: &'a StripedRwLock<T>,
    _guard: std::sync::RwLockReadGuard<'a, ()>,
}

impl<T> std::ops::Deref for StripedReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `_guard` holds a shared lock preventing exclusive writers.
        unsafe { &*self.lock.data.get() }
    }
}

struct StripedWriteGuard<'a, T> {
    lock: &'a StripedRwLock<T>,
    // Field drop order releases stripes -> legacy -> write_gate (reverse of acquisition).
    _stripes: Option<[std::sync::RwLockWriteGuard<'a, ()>; VIEW_STRIPES]>,
    _legacy: std::sync::RwLockWriteGuard<'a, ()>,
    _gate: Option<std::sync::MutexGuard<'a, ()>>,
}

impl<T> std::ops::Deref for StripedWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: exclusive write guards are held for the lifetime of `self`.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> std::ops::DerefMut for StripedWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: exclusive write guards are held for the lifetime of `self`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> StripedRwLock<T> {
    const fn new(data: T) -> Self {
        Self {
            legacy: std::sync::RwLock::new(()),
            write_gate: std::sync::Mutex::new(()),
            stripes: [const { AlignedRwLock::new() }; VIEW_STRIPES],
            data: std::cell::UnsafeCell::new(data),
        }
    }

    #[inline]
    fn thread_stripe() -> usize {
        static NEXT_STRIPE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        thread_local! {
            static STRIPE: usize = NEXT_STRIPE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & (VIEW_STRIPES - 1);
        }
        STRIPE.with(|&s| s)
    }

    #[inline]
    fn read_lock(&self, striped: bool, on_wait: impl FnOnce(std::time::Instant)) -> StripedReadGuard<'_, T> {
        let lock = if striped { &self.stripes[Self::thread_stripe()].0 } else { &self.legacy };
        let guard = match lock.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let g = lock.read().unwrap_or_else(|e| e.into_inner());
                on_wait(started);
                g
            }
        };
        StripedReadGuard { lock: self, _guard: guard }
    }

    #[inline]
    fn write_lock(&self, striped: bool, on_wait: impl FnOnce(std::time::Instant)) -> StripedWriteGuard<'_, T> {
        let full = striped || cfg!(test);
        if !full {
            let legacy = match self.legacy.try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let started = std::time::Instant::now();
                    let g = self.legacy.write().unwrap_or_else(|e| e.into_inner());
                    on_wait(started);
                    g
                }
            };
            return StripedWriteGuard {
                lock: self,
                _stripes: None,
                _legacy: legacy,
                _gate: None,
            };
        }
        let mut waited_start: Option<std::time::Instant> = None;
        let gate = match self.write_gate.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited_start.get_or_insert_with(std::time::Instant::now);
                self.write_gate.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        let legacy = match self.legacy.try_write() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited_start.get_or_insert_with(std::time::Instant::now);
                self.legacy.write().unwrap_or_else(|e| e.into_inner())
            }
        };
        let stripes = std::array::from_fn(|i| match self.stripes[i].0.try_write() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited_start.get_or_insert_with(std::time::Instant::now);
                self.stripes[i].0.write().unwrap_or_else(|e| e.into_inner())
            }
        });
        if let Some(started) = waited_start {
            on_wait(started);
        }
        StripedWriteGuard {
            lock: self,
            _stripes: Some(stripes),
            _legacy: legacy,
            _gate: Some(gate),
        }
    }
}

#[inline]
fn views_striped() -> bool {
    #[cfg(windows)]
    {
        crate::shadow::list_fast_v2()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: StripedRwLock<Views> = StripedRwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
    ownerless: std::collections::VecDeque::new(),
});

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures: 4,194,304
/// after half an hour of play), every placed view it writes becomes such an
/// entry, some 15,000 a second: kept for the run they took 16.7 GB after 70
/// minutes and the frame rate fell by half. A descriptor names the view it
/// was written with for a frame or a few, so the oldest of a million are
/// long out of use; one naming a freed entry reads as stale (no view).
/// `VICTORY_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap_from(env_val: Option<&str>, cache_diet: bool) -> usize {
    env_val
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(if cache_diet { 1 << 17 } else { 1 << 20 })
}

fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        #[cfg(windows)]
        let diet = crate::pipeline::cache_diet();
        #[cfg(not(windows))]
        let diet = false;
        ownerless_cap_from(std::env::var("VICTORY_OWNERLESS_VIEWS").ok().as_deref(), diet)
    })
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Diagnostics: which words of placed views' shapes vary. Each new shape's
/// 29 words (unordered, the resource's 14, the view's 14 without its
/// address) go into a set per word, of at most 4,096 values; at 1,000 shapes
/// and then every 50,000 the distinct values per word are logged, with the
/// last shape's words. (Shapes were meant to be as many as the title has
/// kinds of textures and buffers; run leak1 filled all 4,194,304.)
#[cfg(all(windows, feature = "diagnostics"))]
fn shape_census(shape: &Shape, count: usize) {
    use std::collections::HashSet;
    static SEEN: std::sync::Mutex<Vec<HashSet<u32>>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.is_empty() {
        seen.resize_with(29, HashSet::new);
    }
    let (unordered, resource, rest) = shape;
    let words: Vec<u32> = std::iter::once(u32::from(*unordered)).chain(resource.iter().copied()).chain(rest.iter().copied()).collect();
    for (set, &w) in seen.iter_mut().zip(&words) {
        if set.len() < 4096 {
            set.insert(w);
        }
    }
    if count == 1000 || (count > 0 && count.is_multiple_of(50_000)) {
        let distinct: Vec<String> = seen.iter().map(|s| s.len().to_string()).collect();
        let last: Vec<String> = words.iter().map(|w| format!("{w:x}")).collect();
        tracing::info!(
            shapes = count,
            "placed view shapes, distinct values per word (0 unordered, 1-14 the resource, 15-24 the view's words 0-9, 25-28 its words 12-15): {}; the last: {}",
            distinct.join(" "),
            last.join(" ")
        );
    }
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        shape_census(&shape, self.shapes.len());
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        self.entry_kept_tracked(view, cap).0
    }

    /// Single-traversal variant of [`entry_kept`](Self::entry_kept) returning
    /// `(words, newly_tracked_resources, evicted_ownerless)` so global callers
    /// can maintain [`BY_RES_FILTER`] and [`VIEWS_INVALIDATE_EPOCH`] without
    /// extra `BTreeMap` lookups under `views_write()`.
    fn entry_kept_tracked(&mut self, view: View, cap: usize) -> ([u32; 2], [usize; 2], bool) {
        let res = view.resources();
        let ownerless = res == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let (words, fresh, new_res) = self.entry_made_tracked(view);
        let mut evicted = false;
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                if self.free_ownerless(i, generation) {
                    evicted = true;
                }
            }
        }
        (words, new_res, evicted)
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    /// Returns `true` if the entry was freed.
    fn free_ownerless(&mut self, i: u32, generation: u32) -> bool {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return false;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return false;
        }
        self.index.remove(&view);
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        self.free.push(i);
        true
    }

    fn entry_made_tracked(&mut self, view: View) -> ([u32; 2], bool, [usize; 2]) {
        use std::collections::btree_map::Entry;
        let mut new_res = [0usize; 2];
        match self.index.entry(view) {
            Entry::Occupied(occ) => {
                let i = *occ.get();
                ([i, self.list[i as usize].1], false, new_res)
            }
            Entry::Vacant(vac) => {
                let view = vac.key().clone();
                let res = view.resources();
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view;
                        i
                    }
                    None => {
                        self.list.push((view, 1));
                        self.list.len() as u32 - 1
                    }
                };
                for (slot, r) in res.into_iter().enumerate() {
                    if r != 0 {
                        let vec = self.by_resource.entry(r).or_default();
                        if vec.is_empty() {
                            new_res[slot] = r;
                        }
                        vec.push(i);
                    }
                }
                vac.insert(i);
                ([i, self.list[i as usize].1], true, new_res)
            }
        }
    }
}

/// Lock-free append-only segmented mirror of `VIEWS.shapes` (`VICTORY_DESC_SLOT_FAST=1`).
///
/// `Views::shapes` is strictly append-only and immutable once pushed, so any
/// thread can read `idx < len` with `Acquire` ordering and zero `VIEWS` locks.
const SHAPE_CHUNK_BITS: usize = 12;
const SHAPE_CHUNK_LEN: usize = 1 << SHAPE_CHUNK_BITS;
const SHAPE_CHUNKS: usize = SHAPES / SHAPE_CHUNK_LEN;

struct ShapeChunk([std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>; SHAPE_CHUNK_LEN]);

impl ShapeChunk {
    fn new_uninit() -> Box<Self> {
        let mut v: Vec<std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>> =
            Vec::with_capacity(SHAPE_CHUNK_LEN);
        for _ in 0..SHAPE_CHUNK_LEN {
            v.push(std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()));
        }
        let arr: Box<[std::cell::UnsafeCell<std::mem::MaybeUninit<Shape>>; SHAPE_CHUNK_LEN]> =
            v.into_boxed_slice().try_into().ok().expect("exact chunk len");
        // SAFETY: `ShapeChunk` is a transparent single-field wrapper around the array.
        unsafe { Box::from_raw(Box::into_raw(arr).cast::<ShapeChunk>()) }
    }
}

struct ShapeTable {
    len: std::sync::atomic::AtomicUsize,
    chunks: [std::sync::atomic::AtomicPtr<ShapeChunk>; SHAPE_CHUNKS],
}

// SAFETY: Slots are written once while holding `views_write()` before `len` is
// published with `Release`; readers check `idx < len.load(Acquire)` and only
// read immutable `Copy` `Shape` values.
unsafe impl Sync for ShapeTable {}

impl ShapeTable {
    const fn new() -> Self {
        Self {
            len: std::sync::atomic::AtomicUsize::new(0),
            chunks: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPE_CHUNKS],
        }
    }

    /// Synchronizes all shapes in `shapes` into the lock-free chunks. Must be
    /// called while holding `views_write()`.
    fn sync_from(&self, shapes: &[Shape]) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let have = self.len.load(Relaxed);
        if have >= shapes.len() {
            return;
        }
        for (idx, &shape) in shapes.iter().enumerate().skip(have) {
            let chunk_idx = idx >> SHAPE_CHUNK_BITS;
            let offset = idx & (SHAPE_CHUNK_LEN - 1);
            let mut ptr = self.chunks[chunk_idx].load(Relaxed);
            if ptr.is_null() {
                ptr = Box::into_raw(ShapeChunk::new_uninit());
                self.chunks[chunk_idx].store(ptr, Release);
            }
            // SAFETY: exclusive writer under `views_write()`, `idx >= have`, `offset < SHAPE_CHUNK_LEN`.
            unsafe {
                (*(*ptr).0[offset].get()).write(shape);
            }
        }
        self.len.store(shapes.len(), Release);
    }

    #[inline]
    fn len(&self) -> usize {
        self.len.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<Shape> {
        use std::sync::atomic::Ordering::Acquire;
        if idx >= self.len.load(Acquire) {
            return None;
        }
        let chunk_idx = idx >> SHAPE_CHUNK_BITS;
        let offset = idx & (SHAPE_CHUNK_LEN - 1);
        let ptr = self.chunks[chunk_idx].load(Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `idx < len` with `Acquire` guarantees `chunks[chunk_idx][offset]` was initialized.
        Some(unsafe { (*(*ptr).0[offset].get()).assume_init_read() })
    }

    #[inline]
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let (unordered, resource, rest) = self.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }
}

static SHAPES_FAST: ShapeTable = ShapeTable::new();

/// Counting filter for keys currently present in `VIEWS.by_resource`
/// (`VICTORY_DESC_SLOT_FAST=1`): lets `forget(resource)` skip `views_write()`
/// in O(1) whenever a dropped resource never had a view in `by_resource`.
const BY_RES_BUCKETS: usize = 4096;
static BY_RES_FILTER: [std::sync::atomic::AtomicU32; BY_RES_BUCKETS] =
    [const { std::sync::atomic::AtomicU32::new(0) }; BY_RES_BUCKETS];

/// Bumped whenever `forget()` or `free_ownerless()` invalidates any table
/// entry in `VIEWS`, validating thread-local `ViewWordCache` hits without locks.
static VIEWS_INVALIDATE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Mirrors `WAITING.len()` so `forget(resource)` skips `WAITING.lock()` when
/// no texture views are waiting on late host copies.
#[cfg(windows)]
static WAITING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn res_filter_bucket(resource: usize) -> usize {
    ((resource >> 4) ^ (resource >> 16) ^ (resource >> 28)) & (BY_RES_BUCKETS - 1)
}

#[inline]
fn shape_hash(shape: &Shape) -> u64 {
    let mut h: u64 = if shape.0 { 0x9e37_79b9_7f4a_7c15 } else { 0x517c_c1b7_2722_0a95 };
    for &w in &shape.1 {
        h = (h ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    for &w in &shape.2 {
        h = (h ^ u64::from(w)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^ (h >> 31)
}

#[inline]
fn view_hash(view: &View) -> u64 {
    let mut h: u64 = match view {
        View::Shader(r, d) => {
            let mut x = (*r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1;
            if let Some(d) = d {
                for &w in d {
                    x = (x ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                }
            }
            x
        }
        View::Unordered(r, c, d) => {
            let mut x = (*r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (*c as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ 2;
            if let Some(d) = d {
                for &w in d {
                    x = (x ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                }
            }
            x
        }
        View::Constant(a, s) => a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(*s) ^ 3,
        View::Sampler(d) => {
            let mut x = 4u64;
            for &w in d {
                x = (x ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            x
        }
        View::ConsoleSampler(d) => {
            let mut x = 5u64;
            for &w in d {
                x = (x ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            x
        }
        View::Placed(u, r, d) => {
            let mut x = u64::from(*u) ^ 6;
            for &w in r {
                x = (x ^ u64::from(w)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            for &w in d {
                x = (x ^ u64::from(w)).wrapping_mul(0x94d0_49bb_1331_11eb);
            }
            x
        }
    };
    h ^= h >> 31;
    h
}

const SHAPE_TLS_CAP: usize = 256;
const VIEW_TLS_CAP: usize = 64;

struct ShapeTlsCache {
    slots: Box<[Option<(u64, Shape, u32)>]>,
}

impl ShapeTlsCache {
    fn new() -> Self {
        Self { slots: vec![None; SHAPE_TLS_CAP].into_boxed_slice() }
    }

    #[inline]
    fn get(&self, h: u64, shape: &Shape) -> Option<u32> {
        let idx = (h as usize) & (SHAPE_TLS_CAP - 1);
        match &self.slots[idx] {
            Some((ch, cs, id)) if *ch == h && cs == shape => Some(*id),
            _ => None,
        }
    }

    #[inline]
    fn put(&mut self, h: u64, shape: Shape, id: u32) {
        let idx = (h as usize) & (SHAPE_TLS_CAP - 1);
        self.slots[idx] = Some((h, shape, id));
    }
}

struct ViewWordTlsCache {
    epoch: u64,
    slots: Box<[Option<(u64, View, [u32; 2])>]>,
}

impl ViewWordTlsCache {
    fn new() -> Self {
        Self { epoch: 0, slots: vec![None; VIEW_TLS_CAP].into_boxed_slice() }
    }

    #[inline]
    fn get(&mut self, epoch: u64, h: u64, view: &View) -> Option<[u32; 2]> {
        if self.epoch != epoch {
            return None;
        }
        let idx = (h as usize) & (VIEW_TLS_CAP - 1);
        match &self.slots[idx] {
            Some((ch, cv, words)) if *ch == h && cv == view => Some(*words),
            _ => None,
        }
    }

    #[inline]
    fn put(&mut self, epoch: u64, h: u64, view: View, words: [u32; 2]) {
        if self.epoch != epoch {
            self.slots.fill(None);
            self.epoch = epoch;
        }
        let idx = (h as usize) & (VIEW_TLS_CAP - 1);
        self.slots[idx] = Some((h, view, words));
    }
}

thread_local! {
    static SHAPE_TLS: std::cell::RefCell<Option<ShapeTlsCache>> = const { std::cell::RefCell::new(None) };
    static VIEW_WORD_TLS: std::cell::RefCell<Option<ViewWordTlsCache>> = const { std::cell::RefCell::new(None) };
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let fast = desc_slot_fast();
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    if fast {
                        let h = shape_hash(&shape);
                        let cached = SHAPE_TLS.with_borrow(|c| c.as_ref().and_then(|c| c.get(h, &shape)));
                        let shape_id = match cached {
                            Some(id) => Some(id),
                            None => {
                                let known = views_read().shape_index.get(&shape).copied();
                                let id = known.or_else(|| {
                                    let mut views = views_write();
                                    let id = views.shape(shape)?;
                                    SHAPES_FAST.sync_from(&views.shapes);
                                    Some(id)
                                });
                                if let Some(id) = id {
                                    // Ensure `SHAPES_FAST` covers any pre-existing shape too.
                                    if (id as usize) >= SHAPES_FAST.len() {
                                        let views = views_write();
                                        SHAPES_FAST.sync_from(&views.shapes);
                                    }
                                    SHAPE_TLS.with_borrow_mut(|c| {
                                        c.get_or_insert_with(ShapeTlsCache::new).put(h, shape, id);
                                    });
                                }
                                id
                            }
                        };
                        if let Some(shape) = shape_id {
                            NAMED_WHOLE[1].fetch_add(1, Relaxed);
                            return placed_words(shape, address);
                        }
                    } else {
                        // Nearly every placed view has a shape seen before.
                        let known = views_read().shape_index.get(&shape).copied();
                        let shape = known.or_else(|| views_write().shape(shape));
                        if let Some(shape) = shape {
                            NAMED_WHOLE[1].fetch_add(1, Relaxed);
                            return placed_words(shape, address);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if fast {
        let epoch = VIEWS_INVALIDATE_EPOCH.load(Acquire);
        let h = view_hash(&view);
        if let Some(words) = VIEW_WORD_TLS.with_borrow_mut(|c| c.as_mut().and_then(|c| c.get(epoch, h, &view))) {
            return words;
        }
        if let Some(words) = views_read().entry_of(&view) {
            let epoch_after = VIEWS_INVALIDATE_EPOCH.load(Acquire);
            if epoch_after == epoch {
                VIEW_WORD_TLS.with_borrow_mut(|c| {
                    c.get_or_insert_with(ViewWordTlsCache::new).put(epoch, h, view, words);
                });
            }
            return words;
        }
        let (words, epoch_now) = {
            let mut views = views_write();
            let (words, new_res, evicted) = views.entry_kept_tracked(view.clone(), ownerless_cap());
            for r in new_res {
                if r != 0 {
                    BY_RES_FILTER[res_filter_bucket(r)].fetch_add(1, Release);
                }
            }
            if evicted {
                VIEWS_INVALIDATE_EPOCH.fetch_add(1, Release);
            }
            (words, VIEWS_INVALIDATE_EPOCH.load(Acquire))
        };
        VIEW_WORD_TLS.with_borrow_mut(|c| {
            c.get_or_insert_with(ViewWordTlsCache::new).put(epoch_now, h, view, words);
        });
        return words;
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> StripedReadGuard<'static, Views> {
    VIEWS.read_lock(views_striped(), |started| {
        waited(1, started);
    })
}

fn views_write() -> StripedWriteGuard<'static, Views> {
    VIEWS.write_lock(views_striped(), |started| {
        waited(1, started);
    })
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
/// Lock-free mirror of `!MADE_LATE.is_empty()` so [`make_waiting`] skips
/// locking on submissions with no newly-made textures.
#[cfg(windows)]
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    let mut made = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
    made.push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        let over = slots.len() > MOST;
        if desc_slot_fast() {
            WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
        }
        over
    };
    // A small texture written through unordered access alone may be taken
    // from the heap by index only, by the programs that write it and those
    // that read it: no list would ever name it, and the slot would wait for
    // ever (`crate::resource::made_with_its_view`).
    static UNORDERED_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = !many && crate::resource::made_with_its_view(resource as This);
    if now {
        let n = UNORDERED_NOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                "host copies made for small unordered-access textures when their views were written into the view heap, since the start (VICTORY_UNORDERED_NOW_KB)"
            );
        }
    }
    if many || now {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let made = {
        let mut guard = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *guard)
    };
    for resource in made {
        let handles = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let removed = waiting.remove(&resource);
            if desc_slot_fast() {
                WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
            }
            removed
        };
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

// Slot eviction (`VICTORY_SLOT_EVICT=1`, `crate::resource::slot_evict`): memory stack by
// skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0), patch 06 and its base.

/// For `crate::resource::slot_evict`: of the host textures `raws` (raw
/// pointer to title texture), those shown only by title slots a draw makes
/// again by itself (`HostHeap::slots_showing`), with those slots as (heap,
/// index). A texture any other slot shows is left out (the third result
/// counts them). So is one any of whose slots a draw's table showed after
/// frame `cutoff` (the second result counts them): a texture drawn through
/// a table every frame never asks for its host copy again, so its last use
/// is old although it is on screen. The fourth result: with
/// `VICTORY_SAMPLED_MARKS=1`, the textures left out for the third reason
/// that no shader marked since `cutoff` through any of their slots, and no
/// table showed (`crate::sampled`): those eviction could take if it trusted
/// the marks. With `VICTORY_SAMPLED_EVICT=1` it does, for those whose
/// other slots are all a draw's to make again: their slots picked by index
/// come with the others, flagged (the third field), and are queued again
/// once a shader reads them (`crate::sampled::evicted`).
#[cfg(windows)]
#[allow(clippy::type_complexity)]
pub(crate) fn evictable_slots(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> (std::collections::HashMap<usize, Vec<(usize, u32, bool)>>, u64, u64, Vec<usize>) {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<(usize, u32, bool)>> = std::collections::HashMap::new();
    let mut blocked = std::collections::HashSet::new();
    // Blocked for another reason than being picked by index.
    let mut other = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut sampled = std::collections::HashSet::new();
    {
        // (The heaps stay while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: a registered heap, live while the lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            for (index, raw, ok, lately, indexed) in host.slots_showing(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if crate::sampled::sampled_since(index, cutoff).unwrap_or(true) {
                    sampled.insert(raw);
                }
                if ok || indexed {
                    by_texture.entry(raw).or_default().push((at, index, indexed));
                }
                if !ok {
                    blocked.insert(raw);
                }
                if !ok && !indexed {
                    other.insert(raw);
                }
            }
        }
    }
    let kept = seen.iter().filter(|raw| !blocked.contains(raw)).count() as u64;
    let cold = blocked
        .iter()
        .filter(|raw| !sampled.contains(raw) && !seen.contains(raw))
        .filter_map(|raw| raws.get(raw).copied())
        .collect();
    let trusted = crate::sampled::evict_on();
    by_texture.retain(|raw, _| {
        !seen.contains(raw) && (!blocked.contains(raw) || trusted && !other.contains(raw) && !sampled.contains(raw))
    });
    (
        by_texture.into_iter().filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots))).collect(),
        kept,
        blocked.len() as u64,
        cold,
    )
}

/// `VICTORY_SLOT_EVICT_TRY=1` (off by default; upstream cf338eab): slot
/// eviction ([`evict_slots`]) does not wait for a slot another thread is
/// making (the texture stays: `busy`), and resets a slot only if it still
/// shows the texture let go.
#[cfg(windows)]
pub(crate) fn slot_evict_try() -> bool {
    static TRY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRY.get_or_init(|| std::env::var_os("VICTORY_SLOT_EVICT_TRY").is_some_and(|v| v == "1"))
}

/// Puts the slots of title texture `resource` back to waiting for its host
/// copy ([`evictable_slots`]): null now, made again when the texture is
/// ([`make_waiting`]) or after the draw that reads them through a table.
/// Returns how many were made. Called before the host copy is let go.
#[cfg(windows)]
pub(crate) fn evict_slots(
    resource: usize,
    expected: Option<usize>,
    slots: &[(usize, u32, bool)],
    refs: &mut Vec<ViewRefs>,
) -> (u64, bool) {
    let try_only = slot_evict_try();
    let (mut n, mut busy) = (0, false);
    for &(at, index, indexed) in slots {
        // (The heap stays while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: a registered heap, live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        // The sweep holds the textures registry until it has visited every slot.
        refs.push(ViewRefs::default());
        let Some(evicted) = host.texture_slot_evicted(index, try_only, expected, refs.last_mut().unwrap()) else {
            busy = true;
            continue;
        };
        if evicted {
            drop(heaps);
            if indexed {
                crate::sampled::evicted(at, index);
            }
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    (n, busy)
}

/// A host descriptor observed by an off-thread / aside slot-eviction scan
/// (`VICTORY_SLOT_EVICT_ASIDE` / `VICTORY_SWEEP_OFF_THREAD`).
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) struct EvictionSlot {
    pub(crate) heap: usize,
    pub(crate) heap_id: u64,
    pub(crate) index: u32,
    pub(crate) indexed: bool,
    pub(crate) key: u64,
}

/// Identity-carrying variant of [`evictable_slots`] for
/// `VICTORY_SLOT_EVICT_ASIDE` / `VICTORY_SWEEP_OFF_THREAD`. Must be called
/// without `crate::resource::textures()` held.
#[cfg(windows)]
#[allow(clippy::type_complexity)]
pub(crate) fn evictable_slots_checked(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> (std::collections::HashMap<usize, Vec<EvictionSlot>>, u64, u64, Vec<usize>) {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<EvictionSlot>> = std::collections::HashMap::new();
    let mut blocked = std::collections::HashSet::new();
    let mut other = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut sampled = std::collections::HashSet::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: a registered heap, live while the lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            for (index, raw, key, ok, lately, indexed) in host.slots_showing_checked(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if crate::sampled::sampled_since(index, cutoff).unwrap_or(true) {
                    sampled.insert(raw);
                }
                if ok || indexed {
                    by_texture.entry(raw).or_default().push(EvictionSlot {
                        heap: at,
                        heap_id: host.id(),
                        index,
                        indexed,
                        key,
                    });
                }
                if !ok {
                    blocked.insert(raw);
                }
                if !ok && !indexed {
                    other.insert(raw);
                }
            }
        }
    }
    let kept = seen.iter().filter(|raw| !blocked.contains(raw)).count() as u64;
    let cold = blocked
        .iter()
        .filter(|raw| !sampled.contains(raw) && !seen.contains(raw))
        .filter_map(|raw| raws.get(raw).copied())
        .collect();
    let trusted = crate::sampled::evict_on();
    by_texture.retain(|raw, _| {
        !seen.contains(raw) && (!blocked.contains(raw) || trusted && !other.contains(raw) && !sampled.contains(raw))
    });
    (
        by_texture.into_iter().filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots))).collect(),
        kept,
        blocked.len() as u64,
        cold,
    )
}

/// For slot eviction aside (`VICTORY_SLOT_EVICT_ASIDE` /
/// `VICTORY_SWEEP_OFF_THREAD`): whether every slot in `slots` still belongs
/// to a live heap, still views `raw` with the same `Made` key, and is still
/// evictable. Must be called without `crate::resource::textures()` held.
#[cfg(windows)]
pub(crate) fn slots_still_evictable(raw: usize, slots: &[EvictionSlot], frame: u64, cutoff: u64) -> bool {
    let indexed = slots.iter().any(|slot| slot.indexed);
    if indexed && !crate::sampled::evict_on() {
        return false;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    slots.iter().all(|slot| {
        let at = slot.heap;
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            return false;
        }
        if indexed && crate::sampled::sampled_since(slot.index, cutoff).unwrap_or(true) {
            return false;
        }
        // SAFETY: a registered heap, live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        heap.host
            .get()
            .and_then(|h| h.as_ref())
            .is_some_and(|host| host.slot_still_evictable(slot, raw, frame, cutoff))
    })
}

/// Identity-checked, non-blocking variant of [`evict_slots`] for
/// `VICTORY_SLOT_EVICT_ASIDE` / `VICTORY_SWEEP_OFF_THREAD`. Must be called
/// without `crate::resource::textures()` held; `refs` must be dropped by the
/// caller after all locks are released.
#[cfg(windows)]
pub(crate) fn evict_slots_checked(
    resource: usize,
    raw: usize,
    slots: &[EvictionSlot],
    refs: &mut Vec<ViewRefs>,
) -> (u64, bool) {
    let (mut n, mut changed) = (0, false);
    for slot in slots {
        let EvictionSlot { heap: at, index, indexed, .. } = *slot;
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: a registered heap, live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        refs.push(ViewRefs::default());
        let Some(evicted) = host.texture_slot_evicted_checked(slot, raw, refs.last_mut().unwrap()) else {
            changed = true;
            continue;
        };
        if evicted {
            drop(heaps);
            if indexed {
                crate::sampled::evicted(at, index);
            }
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    (n, changed)
}

#[cfg(all(test, windows))]
pub(crate) fn with_texture_eviction_heap<T>(test: impl FnOnce(usize, &host::HostHeap) -> T) -> T {
    #[repr(C)]
    struct HeapWithPlacement {
        desc: HeapDesc,
        placement: Placement,
    }
    let spec = HeapWithPlacement {
        desc: HeapDesc { kind: VIEWS_KIND, count: 1, flags: SHADER_VISIBLE, nodes: 0 },
        placement: Placement { address: 0, size: 0 },
    };
    let mut at = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &spec.desc, &HEAP_IIDS[0], &mut at), crate::object::S_OK);
    let result = {
        let host = heap(at).host().expect("test descriptor heap");
        test(at as usize, host)
    };
    assert_eq!(release(at), 0);
    result
}

/// Slot `index` of heap `at`, picked by index and put back to null by slot
/// eviction, was read by a shader since (`crate::sampled`): queued again
/// ([`HostHeap::texture_slot_sampled_again`]) if the heap is still there.
#[cfg(windows)]
pub(crate) fn sampled_again(at: usize, index: u32) {
    // (The heap stays while the lock is held: `mirror`.)
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == at) {
        return;
    }
    // SAFETY: a registered heap, live while the lock is held.
    if let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() {
        host.texture_slot_sampled_again(index);
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let fast = desc_slot_fast();
    #[cfg(windows)]
    if !fast || WAITING_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        waiting.remove(&resource);
        if fast {
            WAITING_COUNT.store(waiting.len(), std::sync::atomic::Ordering::Release);
        }
    }
    if fast && BY_RES_FILTER[res_filter_bucket(resource)].load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    if fast {
        BY_RES_FILTER[res_filter_bucket(resource)].fetch_sub(1, std::sync::atomic::Ordering::Release);
        VIEWS_INVALIDATE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        // A torn record can carry the next generation before this entry is reused.
        // Leave no address in the free slot for a held lookup to promote.
        #[cfg(windows)]
        if hold_views() {
            views.list[i as usize].0 = View::Shader(0, None);
        }
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            if desc_slot_fast()
                && let Some(view) = SHAPES_FAST.placed_of(i, generation)
            {
                return Some(view);
            }
            views_read().placed_of(i, generation)
        }
        _ => None,
    }
}

/// References acquired under VIEWS, including a UAV's counter. Drop these after
/// releasing VIEWS and any Made stripe: the last release calls `forget`.
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct ViewRefs([Option<crate::resource::Held>; 2]);

#[cfg(windows)]
pub(crate) type HeldView = (View, ViewRefs);

#[cfg(windows)]
impl ViewRefs {
    /// Use fresh storage for each lookup. A failed second promotion leaves the
    /// first reference here so even that release takes place outside the locks.
    fn at(&mut self, i: u32, generation: u32) -> Option<View> {
        if generation >> KIND_SHIFT != 0 || !hold_views() {
            return view_at(i, generation);
        }
        // Storage already holding a reference from an earlier lookup (a reuse;
        // it panicked the heap-sync thread on 5 Dec and the card hung after):
        // look up without holding rather than drop a hold under the locks.
        if self.0.iter().any(Option::is_some) {
            return view_at(i, generation);
        }
        let views = views_read();
        let (view, current) = views.list.get(i as usize)?;
        if *current != generation {
            return None;
        }
        for (held, address) in self.0.iter_mut().zip(view.resources()) {
            if address != 0 {
                assert!(held.is_none());
                *held = Some(crate::resource::Held::try_hold(address as This)?);
            }
        }
        Some(view.clone())
    }
}

/// On by default because a final title release can free an object during a
/// descriptor read or upload. VICTORY_VIEW_HELD=0 restores raw lookups.
#[cfg(windows)]
fn hold_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_HELD").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
fn view_held_at(i: u32, generation: u32) -> Option<HeldView> {
    let mut refs = ViewRefs::default();
    Some((refs.at(i, generation)?, refs))
}

/// Whether `view_held_at(i, generation)` would return `Some(...)`, without
/// cloning `View` or incrementing/decrementing COM reference counts
/// (`VICTORY_HEAP_SYNC_TRIM=1`).
#[cfg(windows)]
pub(crate) fn view_live_at(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let Some((view, current)) = views.list.get(i as usize) else {
                return false;
            };
            if *current != generation {
                return false;
            }
            if !hold_views() {
                return true;
            }
            view.resources()
                .into_iter()
                .filter(|&addr| addr != 0)
                .all(|addr| crate::object::is_alive(addr as This))
        }
        CONSTANT => true,
        PLACED => {
            let shape = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            if desc_slot_fast() && shape < SHAPES_FAST.len() {
                return true;
            }
            shape < views_read().shapes.len()
        }
        _ => false,
    }
}

#[cfg(windows)]
pub(crate) fn view_held(handle: u64) -> Option<HeldView> {
    let [_, i, generation] = record_at(handle)?;
    view_held_at(i, generation)
}

/// For `VICTORY_FIRST_UPLOAD_SIZED`: what the first-upload pass weighs of
/// the resource of the shader view at `handle`, if the slot's record still
/// names exactly `expected` (the view the pass read before), from one copy
/// of its description (PORT-REVIEW finding 4). `None`: the record changed
/// or went stale since; the caller weighs nothing and looks again later.
///
/// Lifetime: the description is copied under the views' read lock with the
/// record's generation current. The title's last release of a resource
/// takes this lock as writer in `forget` (from the resource's `Drop`)
/// before its box is freed, and makes the record stale there, so the copy
/// is of a live resource. Lock order: the views' read lock alone, nothing
/// taken under it; only a 56-byte copy is made under it, the layout is
/// computed after it is let go (descriptor writers wait on it).
#[cfg(windows)]
pub(crate) fn shader_view_snapshot(handle: u64, expected: &View) -> Option<crate::resource::ShaderViewLooks> {
    let View::Shader(object, _) = expected else { return None };
    // A view of no resource: nothing the title fills (`title_fills` of null).
    if *object == 0 {
        return Some(crate::resource::ShaderViewLooks::HostFilled);
    }
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG || generation >> KIND_SHIFT != 0 {
        return None;
    }
    let desc = {
        let views = views_read();
        let (view, current) = views.list.get(i as usize)?;
        if *current != generation || view != expected {
            return None;
        }
        crate::resource::desc_copy(*object as crate::object::This)?
    };
    Some(crate::resource::shader_view_looks(&desc))
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// A null `desc` leaves the slot as it was, so the view written there
/// before stays live. `VICTORY_NULL_CBV=1` (off by default; may flip while
/// the title runs): it writes a null constant buffer view
/// (`Constant(0, 0)`, which the host makes as a null view: no shadow is
/// found at address 0, and the slot is written with `null_for`), as D3D12's
/// `CreateConstantBufferView` does with a null description. Upstream
/// 42fe996e (makmatvey's fix, Marvisak/VIctory#2449); upstream measured
/// nothing.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    } else if crate::asked_for!("VICTORY_NULL_CBV") {
        record(handle, View::Constant(0, 0));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// A placed view as the title gives it carries bytes no view reads: the
/// padding of the resource description (words 1 and 13), of a shader
/// resource view's description (word 3), and the union's words past the
/// member of the view's dimension. The title leaves them as its stack held
/// them, so nearly every view of placed memory was a shape of its own: run
/// leak1 filled the 4,194,304 shapes the records can name in 20 minutes on
/// the water, then made 5.6 million table entries that nothing lets go
/// (3.3 GB), and the frame time doubled; the reported slow-down, white
/// picture and stuttering sound after long play. Those bytes are cleared.
/// With `VICTORY_PLACED_FOLD=1`, a buffer view's first element is folded
/// into its address and its buffer's width made the view's own length, so
/// views of one ring of buffers at many offsets are one shape (off: it
/// swapped clothing for single frames).
/// `VICTORY_PLACED_NORMAL=0`: kept as the title gave them, as before.
/// `VICTORY_PLACED_FOLD=1`: [`normal_placed`] also folds a buffer view's
/// first element into its address.
fn placed_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_FOLD").is_some_and(|v| v == "1"))
}

fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_NORMAL").is_none_or(|v| v != "0")) {
        return (resource, desc);
    }
    resource[1] = 0;
    resource[13] = 0;
    // The union's first word, and the words of the dimension's member
    // (unknown dimensions keep all of them).
    let (start, used) = if unordered {
        (2, match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        })
    } else {
        desc[3] = 0;
        (4, match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        })
    };
    for w in &mut desc[(start + used).min(10)..10] {
        *w = 0;
    }
    // A buffer view of a buffer: its first element into its address
    // (`VICTORY_PLACED_FOLD=1`; off by default). With it on, characters'
    // clothing and caps changed to other variants of theirs for single frames
    // in cutscenes (the boat ride, RTX 5070, 2026-11-27): views the title
    // keeps apart were taken for one. `VICTORY_PLACED_NORMAL=0` (no
    // clearing either) had it gone too; the clearing above alone was our
    // own before this merge, and keeps the shapes from leaking.
    if resource[0] == 1 && desc[1] == 1 && placed_fold() {
        let (count, stride, flags) = if unordered { (desc[4], desc[5], desc[8]) } else { (desc[6], desc[7], desc[8]) };
        // (Raw: a flag of 1 in both kinds of view.)
        let element = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
        };
        if element > 0 {
            let first = u64::from(desc[start]) | u64::from(desc[start + 1]) << 32;
            let address = (u64::from(desc[10]) | u64::from(desc[11]) << 32).wrapping_add(first.wrapping_mul(element));
            let len = u64::from(count) * element;
            (desc[start], desc[start + 1]) = (0, 0);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            (resource[4], resource[5]) = (len as u32, (len >> 32) as u32);
        }
    }
    (resource, desc)
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

fn copy_bytes(dst: u64, src: u64, len: usize) {
    // SAFETY: both ranges are descriptor slots the title owns.
    #[cfg(windows)]
    unsafe {
        crate::titlewrite::put(dst as *mut u8, src as *const u8, len)
    };
    // SAFETY: as above.
    #[cfg(not(windows))]
    unsafe {
        std::ptr::copy(src as *const u8, dst as *mut u8, len)
    };
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        copy_bytes(dst, src, len as usize);
        #[cfg(windows)]
        mirror_range(dst, count, step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    #[cfg(windows)]
    if host::queue_snapshot_active() || desc_slot_fast() {
        let use_snapshot = host::queue_snapshot_active();
        let step = u64::from(step);
        let range_at = |starts: *const u64, sizes: *const u32, i: usize| -> (u64, u32) {
            // SAFETY: the title passes `n` starts and sizes (or null sizes).
            unsafe { (*starts.add(i), if sizes.is_null() { 1 } else { *sizes.add(i) }) }
        };
        let mut di = 0usize;
        let (mut to, mut room) = (0u64, 0u32);
        let mut copied_total = 0u64;
        let mut skipped_any = false;
        let mut written_segments: Vec<(u64, u32)> = Vec::new();
        'outer: for si in 0..src_ranges as usize {
            let (mut from, mut left) = range_at(src_starts, src_sizes, si);
            while left > 0 {
                while room == 0 {
                    if di >= dst_ranges as usize {
                        break 'outer;
                    }
                    (to, room) = range_at(dst_starts, dst_sizes, di);
                    di += 1;
                }
                let n = left.min(room);
                let bytes = u64::from(n) * step;
                if to != 0 && from != 0 {
                    copy_bytes(to, from, bytes as usize);
                    if skipped_any {
                        written_segments.push((to, n));
                    } else {
                        copied_total += u64::from(n);
                    }
                } else if !skipped_any {
                    skipped_any = true;
                    let mut rem = copied_total;
                    for j in 0..dst_ranges as usize {
                        if rem == 0 {
                            break;
                        }
                        let (d, c) = range_at(dst_starts, dst_sizes, j);
                        let take = rem.min(u64::from(c)) as u32;
                        if take > 0 && d != 0 {
                            written_segments.push((d, take));
                        }
                        rem -= u64::from(take);
                    }
                }
                (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
            }
        }
        if skipped_any {
            if !written_segments.is_empty() {
                if use_snapshot {
                    mirror_ranges(step, written_segments.into_iter());
                } else {
                    mirror_ranges_fast(step, written_segments.into_iter());
                }
            }
        } else if copied_total > 0 {
            let mut rem = copied_total;
            let iter = (0..dst_ranges as usize).map_while(|j| {
                if rem == 0 {
                    return None;
                }
                let (d, c) = range_at(dst_starts, dst_sizes, j);
                let take = rem.min(u64::from(c)) as u32;
                rem -= u64::from(take);
                Some((d, take))
            });
            if use_snapshot {
                mirror_ranges(step, iter);
            } else {
                mirror_ranges_fast(step, iter);
            }
        }
        return;
    }
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
        refresh_shader_heap_bounds(&heaps);
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    #[cfg(windows)]
    #[test]
    fn held_view_keeps_resources_until_drop() {
        let resource = crate::resource::test_buffer(256);
        let counter = crate::resource::test_buffer(256);
        let release = slot::<extern "system" fn(This) -> u32>(resource, 0x10);
        let [i, generation] = words_for(View::Unordered(resource as usize, counter as usize, None));
        let record = [VIEW_TAG, i, generation];
        let handle = record.as_ptr() as u64;
        let (_, refs) = view_held(handle).unwrap();
        assert_eq!(release(resource), 1);
        assert_eq!(release(counter), 1);
        assert!(crate::resource::buffer_bytes(resource).is_some());
        drop(refs);
        assert!(view_held(handle).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn held_view_rejects_releasing_counter() {
        let resource = crate::resource::test_buffer(256);
        let counter = crate::resource::test_buffer(256);
        let release = slot::<extern "system" fn(This) -> u32>(resource, 0x10);
        let [i, generation] = words_for(View::Unordered(resource as usize, counter as usize, None));
        // Model the interval between the final decrement and descriptor::forget.
        assert_eq!(crate::object::release(counter), 0);
        assert!(view_held_at(i, generation).is_none());
        assert_eq!(release(resource), 0, "partial promotion released");
        assert_eq!(crate::object::add_ref(counter), 1, "counter stayed at zero");
        assert_eq!(release(counter), 0);
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// Two placed views alike but for the words their kind does not use
    /// (the padding after the component mapping, the union's unused tail)
    /// are one record; a used word still tells them apart.
    #[test]
    fn placed_views_ignore_unused_view_words() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        // A structured buffer view: words 4-5 first element, 6 count, 7
        // stride, 8 flags; 3 and 9 are not used.
        let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        // An unordered buffer view: words 2-3 first element, 4 count, 5
        // stride, 6-7 counter offset, 8 flags; 9 is not used.
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        for (unordered, create, desc, unused, used) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _), srv, [3usize, 9], 6usize),
            (true, create_placed_uav, uav, [9, 9], 4),
        ] {
            create(null, &resource, &desc, handle);
            let first = slot;
            // Kept as `normal_placed` makes it (a buffer view's first element folded into its address).
            let (r, d) = normal_placed(unordered, resource, desc);
            assert_eq!(view(handle), Some(View::Placed(unordered, r, d)));
            let mut noisy = desc;
            for w in unused {
                noisy[w] = 0xdead_beef;
            }
            create(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "unused words left out");
            let mut other = desc;
            other[used] += 1;
            create(null, &resource, &other, handle);
            assert_ne!(slot, first, "a used word counts");
        }
        // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
        let mut tex = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0];
        create_placed_srv(null, &resource, &tex, handle);
        tex[3] = 0;
        (tex[8], tex[9]) = (0, 0);
        assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
    }

    #[test]
    fn placed_views_share_resources_across_description_padding() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let expected = resource;
        for (unordered, create) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            resource[1] = 0xaaaa_aaaa;
            resource[13] = 0xbbbb_bbbb;
            create(null, &resource, &view_desc, handle);
            assert_eq!(slot, first);
            assert_eq!(
                view(handle),
                Some(View::Placed(unordered, expected, view_desc))
            );
            let mut other = resource;
            other[12] = 4;
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first);
        }
    }

    /// A null constant buffer view description: off, the view there before
    /// stays (as before); what `VICTORY_NULL_CBV=1` records instead,
    /// `Constant(0, 0)`, takes the place of the view there before, after a
    /// CBV and after an SRV (upstream 42fe996e's test).
    #[test]
    fn a_null_cbv_clears_the_view_there_before() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let at = slots.as_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], at);
        assert_eq!(view(at), Some(View::Constant(0x1_0000_1000, 256)));
        if !crate::asked_for!("VICTORY_NULL_CBV") {
            create_cbv(null, std::ptr::null(), at);
            assert_eq!(view(at), Some(View::Constant(0x1_0000_1000, 256)));
        }
        record(at, View::Constant(0, 0));
        assert_eq!(view(at), Some(View::Constant(0, 0)));
        create_srv(null, null, std::ptr::null(), at);
        assert_eq!(view(at), Some(View::Shader(0, None)));
        record(at, View::Constant(0, 0));
        assert_eq!(view(at), Some(View::Constant(0, 0)));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Entries of views no resource releases stay under their cap: the
    /// oldest go stale, the newest still name their views, entries are
    /// reused rather than added, and views of resources are never dropped.
    #[test]
    fn ownerless_entries_are_capped() {
        let mut views = Views {
            list: Vec::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
            ownerless: std::collections::VecDeque::new(),
        };
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let named = |views: &Views, words: [u32; 2], view: &View| {
            views.list.get(words[0] as usize).is_some_and(|(v, g)| *g == words[1] && v == view)
        };
        let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
        assert_eq!(views.index.len(), 4, "four kept");
        assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
        for n in 0..6 {
            assert!(!named(&views, words[n], &placed(n as u32)), "entry {n} stale");
        }
        for n in 6..10 {
            assert!(named(&views, words[n], &placed(n as u32)), "entry {n} kept");
        }
        // The same view written again keeps its words.
        assert_eq!(views.entry_kept(placed(9), 4), words[9]);
        // A view of a resource is freed with the resource only.
        let shader = View::Shader(0x1234, None);
        let kept = views.entry_kept(shader.clone(), 4);
        for n in 10..40 {
            views.entry_kept(placed(n), 4);
        }
        assert!(named(&views, kept, &shader));
        assert!(views.list.len() <= 6);
        // 0 keeps them all.
        for n in 40..60 {
            views.entry_kept(placed(n), 0);
        }
        assert_eq!(views.index.len(), 1 + 4 + 20);
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn buffer_views_differing_in_padding_are_one_shape_and_offsets_stay_apart() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A raw buffer view of 17 dwords (format 0x27, raw flag), its
        // resource 0x1_0000 bytes wide; padding as a stack might leave it.
        let resource = |junk: u32, width: u32| -> [u32; 14] {
            [1, junk, 0, 0, width, 0, 1, 0x10001, 0, 1, 0, 1, 0, junk ^ 0x5a5a]
        };
        let view_desc = |junk: u32, first: u32, address: u64| -> [u32; 16] {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
            (d[10], d[11]) = (address as u32, (address >> 32) as u32);
            d[12] = 0x16;
            d
        };
        let base = 0xd_7771_0000u64;
        let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut seen = Vec::new();
        for n in 0..500u32 {
            // Other padding every time, seven offsets into one ring.
            create_placed_srv(null, &resource(n.wrapping_mul(0x9e37_79b9), 0x1_0000), &view_desc(n.wrapping_mul(0x85eb_ca6b), n % 7, base), at);
            let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
            // Padding cleared; the first element and the address kept as given
            // (folding them is VICTORY_PLACED_FOLD=1, off: it swapped clothing).
            assert_eq!(u64::from(d[10]) | u64::from(d[11]) << 32, base);
            assert_eq!((d[4], d[5], d[6], r), (n % 7, 0, 17, kept));
            assert_eq!((r[1], r[13], d[3], d[9]), (0, 0, 0, 0));
            seen.push((r, d[..10].to_vec()));
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 7, "one shape for each offset, whatever the padding");
    }

    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses; words 1 and
        // 13 are the description's padding, which placed views keep as zero.
        let resource: [u32; 14] = std::array::from_fn(|k| if k == 1 || k == 13 { 0 } else { 0x5ee0_0000 + k as u32 });
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        // (As views are kept: their padding cleared, `normal_placed`.)
        let kept = normal_placed(false, resource, desc).0;
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == kept,
            _ => false,
        };
        let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || views_read().shapes.iter().filter(|s| s.1 == kept).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            let (r, d) = normal_placed(false, resource, desc);
            assert_eq!(view(at), Some(View::Placed(false, r, d)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        let (r, d) = normal_placed(true, resource, desc);
        assert_eq!(view(at), Some(View::Placed(true, r, d)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        let (r, d) = normal_placed(false, resource, desc);
        assert_eq!(view(at), Some(View::Placed(false, r, d)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}

#[cfg(test)]
mod desc_slot_fast_view_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier, RwLock};

    #[test]
    fn desc_slot_fast_shapes_and_forget_mt_bench() {
        // 1. Default OFF when env var is unset.
        if std::env::var_os("VICTORY_DESC_SLOT_FAST").is_none() {
            assert!(!desc_slot_fast(), "VICTORY_DESC_SLOT_FAST must default to OFF when unset");
        }

        // 2. Bit-identical ShapeTable decode vs Views::placed_of across 256 shapes & 42-bit addresses.
        let mut views = Views {
            list: Vec::new(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
        };
        let table = ShapeTable::new();
        let mut encoded = Vec::new();
        for s in 0u32..256 {
            let unordered = s % 5 == 0;
            let mut resource = [0u32; 14];
            resource[0] = if s % 7 == 0 { 1 } else { 3 };
            resource[2] = 64 + s * 4;
            resource[5] = 1 + (s % 10);
            resource[12] = s ^ 0xa5a5;
            let mut desc = [0u32; 16];
            desc[0] = 28 + (s % 64);
            desc[1] = 4;
            desc[4] = s % 8;
            let addr: u64 = ((u64::from(s) * 0x1_0001_0000) + 0x10_0000) & ((1u64 << PLACED_ADDRESS_BITS) - 1);
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            desc[15] = s.wrapping_mul(17);

            let (shape, extracted_addr) = shape_of(unordered, &resource, &desc);
            assert_eq!(extracted_addr, addr);
            let id = views.shape(shape).expect("shape id");
            table.sync_from(&views.shapes);
            let [i, gen_word] = placed_words(id, addr);
            assert_eq!(
                table.placed_of(i, gen_word),
                views.placed_of(i, gen_word),
                "ShapeTable::placed_of diverged at shape {s}"
            );
            assert_eq!(table.placed_of(i, gen_word), Some(View::Placed(unordered, resource, desc)));
            encoded.push((i, gen_word, shape, id));
        }

        // 3. ShapeTlsCache hits and ViewWordTlsCache epoch invalidation.
        let mut stls = ShapeTlsCache::new();
        for &(_, _, shape, id) in &encoded {
            let h = shape_hash(&shape);
            stls.put(h, shape, id);
            assert_eq!(stls.get(h, &shape), Some(id));
        }
        let mut vtls = ViewWordTlsCache::new();
        let v_a = View::Shader(0x1000, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
        let h_a = view_hash(&v_a);
        vtls.put(1, h_a, v_a.clone(), [7, 1]);
        assert_eq!(vtls.get(1, h_a, &v_a), Some([7, 1]));
        assert_eq!(vtls.get(2, h_a, &v_a), None, "epoch bump must invalidate TLS cache");
        vtls.put(2, h_a, v_a.clone(), [7, 2]);
        assert_eq!(vtls.get(2, h_a, &v_a), Some([7, 2]));

        // 4. entry_kept_tracked single-traversal parity (including self-counter UAV [r, r] & ownerless eviction).
        let mut ref_views = Views {
            list: Vec::new(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
        };
        let mut fast_views = Views {
            list: Vec::new(),
            free: Vec::new(),
            ownerless: std::collections::VecDeque::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
        };
        let filter: Vec<AtomicU32> = (0..BY_RES_BUCKETS).map(|_| AtomicU32::new(0)).collect();
        let self_uav = View::Unordered(0xdead_0010, 0xdead_0010, None);
        let w_ref = ref_views.entry_kept(self_uav.clone(), 4);
        let (w_fast, new_res, evicted) = fast_views.entry_kept_tracked(self_uav.clone(), 4);
        assert_eq!(w_ref, w_fast);
        assert!(!evicted);
        assert_eq!(new_res, [0xdead_0010, 0], "self-counter UAV must increment resource filter exactly once");
        filter[res_filter_bucket(0xdead_0010)].fetch_add(1, Ordering::Release);
        // Duplicate lookup must report no new_res.
        let (w_fast2, new_res2, evicted2) = fast_views.entry_kept_tracked(self_uav, 4);
        assert_eq!(w_fast2, w_fast);
        assert_eq!(new_res2, [0, 0]);
        assert!(!evicted2);
        // Ownerless eviction test (cap = 4).
        let mut saw_evict = false;
        for c in 0u64..8 {
            let cv = View::Constant(0x2000_0000 + c * 256, 256);
            let wr = ref_views.entry_kept(cv.clone(), 4);
            let (wf, nr, ev) = fast_views.entry_kept_tracked(cv, 4);
            assert_eq!(wr, wf);
            assert_eq!(nr, [0, 0]);
            saw_evict |= ev;
        }
        assert!(saw_evict, "ownerless cap overflow must report eviction for epoch bump");
        assert_eq!(ref_views.by_resource, fast_views.by_resource);
        assert_eq!(ref_views.index, fast_views.index);
        assert_eq!(filter[res_filter_bucket(0xdead_0010)].load(Ordering::Acquire), 1);

        // 5. Multi-threaded contention microbenchmark:
        //    8 reader threads decoding PLACED views + 2 dropper threads forgetting untracked resources.
        const READERS: usize = 8;
        const DROPPERS: usize = 2;
        const READ_ITERS: usize = 50_000;
        const DROP_ITERS: usize = 10_000;
        let words_pairs: Arc<Vec<(u32, u32)>> =
            Arc::new(encoded.iter().map(|&(i, g, _, _)| (i, g)).collect());

        // Baseline: RwLock<Views> read + unconditional write on every drop.
        let base_views = Arc::new(RwLock::new(views));
        let bar_b = Arc::new(Barrier::new(READERS + DROPPERS));
        let sink_b = Arc::new(AtomicU64::new(0));
        let t_base = std::time::Instant::now();
        std::thread::scope(|s| {
            for t in 0..READERS {
                let bv = base_views.clone();
                let wp = words_pairs.clone();
                let bar = bar_b.clone();
                let sink = sink_b.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut acc = 0u64;
                    for k in 0..READ_ITERS {
                        let (i, g) = wp[(k + t * 13) & 255];
                        if let Some(View::Placed(_, _, d)) = bv.read().unwrap().placed_of(i, g) {
                            acc = acc.wrapping_add(u64::from(d[10]));
                        }
                    }
                    sink.fetch_add(acc, Ordering::Relaxed);
                });
            }
            for d in 0..DROPPERS {
                let bv = base_views.clone();
                let bar = bar_b.clone();
                s.spawn(move || {
                    bar.wait();
                    for k in 0..DROP_ITERS {
                        let res = 0x5000_0000 + d * 0x100_0000 + k * 64;
                        let mut g = bv.write().unwrap();
                        let _ = g.by_resource.remove(&res);
                    }
                });
            }
        });
        let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;

        // Fast: lock-free ShapeTable::placed_of + BY_RES_FILTER O(1) atomic skip on drops.
        let fast_table = Arc::new(table);
        let fast_filter: Arc<Vec<AtomicU32>> =
            Arc::new((0..BY_RES_BUCKETS).map(|_| AtomicU32::new(0)).collect());
        let bar_f = Arc::new(Barrier::new(READERS + DROPPERS));
        let sink_f = Arc::new(AtomicU64::new(0));
        let t_fast = std::time::Instant::now();
        std::thread::scope(|s| {
            for t in 0..READERS {
                let ft = fast_table.clone();
                let wp = words_pairs.clone();
                let bar = bar_f.clone();
                let sink = sink_f.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut acc = 0u64;
                    for k in 0..READ_ITERS {
                        let (i, g) = wp[(k + t * 13) & 255];
                        if let Some(View::Placed(_, _, d)) = ft.placed_of(i, g) {
                            acc = acc.wrapping_add(u64::from(d[10]));
                        }
                    }
                    sink.fetch_add(acc, Ordering::Relaxed);
                });
            }
            for d in 0..DROPPERS {
                let bv = base_views.clone();
                let ff = fast_filter.clone();
                let bar = bar_f.clone();
                s.spawn(move || {
                    bar.wait();
                    for k in 0..DROP_ITERS {
                        let res = 0x5000_0000 + d * 0x100_0000 + k * 64;
                        if ff[res_filter_bucket(res)].load(Ordering::Acquire) == 0 {
                            continue;
                        }
                        let mut g = bv.write().unwrap();
                        let _ = g.by_resource.remove(&res);
                    }
                });
            }
        });
        let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sink_b.load(Ordering::Relaxed), sink_f.load(Ordering::Relaxed));
        println!(
            "BENCH[views_lockfree_mt]: base_rwlock={base_ms:.2}ms | fast_shapetable+filter={fast_ms:.2}ms | speedup={:.2}x",
            base_ms / fast_ms.max(0.001)
        );
        // Clean up local ShapeTable chunks allocated in test.
        for chunk in &fast_table.chunks {
            let p = chunk.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !p.is_null() {
                // SAFETY: allocated by `ShapeChunk::new_uninit` in this test.
                unsafe { drop(Box::from_raw(p)) };
            }
        }
    }
}

#[cfg(all(test, windows))]
mod audit_regressions {
    use super::*;
    #[test]
    fn audit_range_matches_individual_with_aliases() {
        let memory = [0u64; 16];
        let start = memory.as_ptr() as u64;
        let register = |start, count| {
            let h = Box::new(Heap {
                object: Object::new(&FUNCTIONS),
                desc: HeapDesc {
                    kind: 0,
                    count,
                    flags: SHADER_VISIBLE,
                    nodes: 0,
                },
                start,
                memory: None,
                host: Default::default(),
                pending: Default::default(),
                written: None,
            });
            SHADER_HEAPS.write().unwrap().push((
                start,
                start + u64::from(count) * 32,
                &*h as *const Heap as usize,
            ));
            h
        };
        let earlier = register(start + 32, 1);
        let later = register(start, 3);
        for i in 0..3 {
            mirror(start + i * 32);
        }
        let take = || {
            (
                std::mem::take(&mut *earlier.pending.lock().unwrap()),
                std::mem::take(&mut *later.pending.lock().unwrap()),
            )
        };
        let expected = take();
        mirror_range(start, 3, 32);
        assert_eq!(take(), expected);
        mirror_ranges(32, [(start, 1), (start + 32, 1), (start + 64, 1)].into_iter());
        assert_eq!(take(), expected);
    }
}

#[cfg(all(test, windows))]
mod round_waits {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    /// Rounds of the test's own (asked for, done): no global is touched.
    fn rounds(asked: u64, done: u64) -> (Mutex<(u64, u64)>, Condvar) {
        (Mutex::new((asked, done)), Condvar::new())
    }

    #[test]
    fn a_round_done_already_is_not_waited_for() {
        let said = AtomicU32::new(0);
        let say = || {
            said.fetch_add(1, Ordering::Relaxed);
        };
        // Even with no patience at all: nothing is waited for, nothing said.
        wait_round(&rounds(3, 3), 3, Duration::ZERO, say);
        wait_round(&rounds(5, 4), 3, Duration::ZERO, say);
        assert_eq!(said.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_long_wait_for_a_round_is_said_once_and_goes_on() {
        let rounds = rounds(5, 3);
        let said = AtomicU32::new(0);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                wait_round(&rounds, 5, Duration::from_millis(20), || {
                    said.fetch_add(1, Ordering::Relaxed);
                })
            });
            // A round that is not its own is done: a wake, not the end.
            rounds.0.lock().unwrap().1 = 4;
            rounds.1.notify_all();
            while said.load(Ordering::Relaxed) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            // Said, and still waiting, whatever wakes it.
            for _ in 0..5 {
                rounds.1.notify_all();
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(!waiter.is_finished(), "the wait ended before its round was done");
            rounds.0.lock().unwrap().1 = 5;
            rounds.1.notify_all();
            waiter.join().unwrap();
        });
        assert_eq!(said.load(Ordering::Relaxed), 1, "a long wait is said once");
    }
}

#[cfg(all(test, windows))]
mod heap_sync_trim_tests {
    use super::*;

    #[test]
    fn heap_sync_trim_defaults_off_when_unset() {
        // Default when VICTORY_HEAP_SYNC_TRIM is unset must be false (today's path).
        if std::env::var_os("VICTORY_HEAP_SYNC_TRIM").is_none() {
            assert!(!heap_sync_trim());
        }
    }

    #[test]
    fn mirrored_query_end_covers_mirrored_and_marks_boundary_page_seen() {
        let page = crate::watch::PAGE as u64;
        assert_eq!(page, 65536);
        let start = 0x10_0000_0000u64;
        let step = 32u64;
        let count = 1_245_184u32;
        let end = start + u64::from(count) * step;

        // Zero mirrored slots: empty query.
        assert_eq!(mirrored_query_end(start, end, step, 0), start);

        // Uncapped heap: exact end.
        assert_eq!(mirrored_query_end(start, end, step, count), end);

        // Capped game view heap (606,783 mirrored of 1,245,184):
        // 606,783 * 32 = 19,417,056 = 296 * 65536 + 18,400 -> 297 pages, skipping 311 tail pages.
        let capped = 606_783u32;
        let q = mirrored_query_end(start, end, step, capped);
        assert_eq!(q, start + 297 * page);
        // Boundary page 296 satisfies Tracked::take's seen.insert check:
        // ((p + 1) * PAGE).min(end) <= q.
        let boundary_page = (start + u64::from(capped) * step - 1) / page;
        assert_eq!(boundary_page, start / page + 296);
        assert!(((boundary_page + 1) * page).min(end) <= q);
        // Every page strictly past boundary_page is excluded.
        assert!((boundary_page + 1) * page >= q);

        // Exact 64 KiB multiple does not spill into the next page.
        let exact = 2048 * 100u32;
        assert_eq!(mirrored_query_end(start, end, step, exact), start + 100 * page);

        // Unaligned heap start still covers all mirrored slots and marks boundary page seen.
        let ustart = 0x20_0000_0020u64;
        let uend = ustart + 5 * page;
        let uq = mirrored_query_end(ustart, uend, step, 3);
        assert_eq!(uq, 0x20_0001_0000u64);
        assert!(uq >= ustart + 3 * step);
        let ub = (ustart + 3 * step - 1) / page;
        assert!(((ub + 1) * page).min(uend) <= uq);
    }

    #[test]
    fn filter_mirrored_parts_preserves_every_mirrored_slot_and_drops_tail() {
        let page = crate::watch::PAGE;
        let start = 0x10_0000_0000usize;
        let step = 32u64;
        let mirrored_count = 606_783u32;
        let mirrored_end = start + mirrored_count as usize * step as usize;
        // Mix of fully-mirrored ranges, boundary-spanning ranges, 4 KiB sub-ranges past
        // mirrored_end inside page 296, and fully-unmirrored tail ranges.
        let taken = vec![
            (start, start + 2 * page),
            (start + 295 * page, start + 297 * page),
            (mirrored_end + 4096, mirrored_end + 8192),
            (start + 300 * page, start + 350 * page),
            (start + 500 * page, start + 608 * page),
        ];

        // Old parts loop.
        let mut old_parts = Vec::new();
        for &(range_from, range_end) in &taken {
            let mut p = range_from & !(page - 1);
            while p < range_end {
                old_parts.push((p.max(range_from), (p + page).min(range_end)));
                p += page;
            }
        }
        // Trimmed parts loop.
        let mut new_parts = Vec::new();
        filter_mirrored_parts(taken, start as u64, step, mirrored_count, &mut new_parts);

        // Every trimmed part must have at least 1 mirrored slot; old had 159 empty tail parts.
        assert!(old_parts.len() > new_parts.len() + 100);
        let collect_slots = |parts: &[(usize, usize)]| -> Vec<u64> {
            let mut out = Vec::new();
            for &(from, to) in parts {
                let slots = changed_slots(from, to, start, step, mirrored_count);
                let first = ((from - start) as u64).div_ceil(step).max(slots.start);
                let lead = start + (first * step) as usize;
                let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                out.extend(first..first + count);
            }
            out
        };
        assert_eq!(collect_slots(&new_parts), collect_slots(&old_parts));
        for &(from, to) in &new_parts {
            assert!(from < to && to <= mirrored_end);
        }
    }

    #[test]
    fn tracked_take_clamped_marks_boundary_seen_and_ignores_unmirrored_tail() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;
        let pages = 8usize;
        let len = pages * page;
        // SAFETY: fresh private write-watched reservation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!base.is_null());
        struct Guard(*mut std::ffi::c_void);
        impl Drop for Guard {
            fn drop(&mut self) {
                // SAFETY: matches VirtualAlloc above.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base);

        let start = base as u64;
        let end = start + len as u64;
        let step = 32u64;
        // Mirrored covers pages 0..=2 plus 575 slots (18,400 bytes) of boundary page 3.
        let mirrored_count = (3 * (page / 32) + 575) as u32;
        let query_end = mirrored_query_end(start, end, step, mirrored_count);
        assert_eq!(query_end, start + 4 * page as u64);

        let tracked = crate::watch::track(start as usize, len, true).expect("write-watched memory tracks");
        // Drain initial dirty state.
        let _ = tracked.take(start as usize, query_end as usize);

        // Write into boundary page 3 (mirrored slot) AND unmirrored tail pages 4..8.
        // SAFETY: inside our committed VirtualAlloc region.
        unsafe {
            *(base as *mut u8).add(3 * page + 64) = 0xAB;
            for p in 4..pages {
                *(base as *mut u8).add(p * page + 128) = 0xCD;
            }
        }
        let taken1 = tracked.take(start as usize, query_end as usize);
        assert!(!taken1.is_empty(), "boundary page write must be seen");
        for &(from, to) in &taken1 {
            assert!(to <= query_end as usize, "unmirrored tail leaked into taken1: {from:#x}..{to:#x}");
        }

        // Second take with no new writes must be empty (boundary page 3 was marked seen).
        let taken2 = tracked.take(start as usize, query_end as usize);
        assert!(taken2.is_empty(), "boundary page stayed sticky dirty: {taken2:?}");

        // Writes strictly in the unmirrored tail (pages 4..8) must not appear in clamped take.
        // SAFETY: inside our committed VirtualAlloc region.
        unsafe {
            for p in 4..pages {
                *(base as *mut u8).add(p * page + 256) = 0xEF;
            }
        }
        let taken3 = tracked.take(start as usize, query_end as usize);
        assert!(taken3.is_empty(), "unmirrored tail writes should be ignored: {taken3:?}");

        // Write to mirrored slot 0 on page 0 must be reported.
        // SAFETY: inside our committed VirtualAlloc region.
        unsafe { *(base as *mut u8).add(16) = 0x42 };
        let taken4 = tracked.take(start as usize, query_end as usize);
        assert!(!taken4.is_empty(), "mirrored page 0 write must be seen");
        assert!(taken4.iter().any(|&(f, t)| f <= start as usize + 16 && start as usize + 16 < t));
    }

    #[test]
    fn view_live_at_matches_view_held_at_for_live_stale_and_dead_resources() {
        // 1. Constant buffer inline view: always live.
        let cwords = constant_words(0x1000_0000, 256).expect("inline constant");
        assert!(view_live_at(cwords[0], cwords[1]));
        assert!(view_held_at(cwords[0], cwords[1]).is_some());

        // 2. Real Object-backed resource: live while refs > 0, false once refs == 0, false after forget.
        static TABLE: crate::object::Table<1> = crate::object::Table([std::ptr::null()]);
        let obj = Box::new(Object::new(&TABLE));
        let ptr: This = (&*obj as *const Object) as This;
        assert_eq!(crate::object::add_ref(ptr), 1);
        let slots = [0u64; 4];
        let handle = slots.as_ptr() as u64;
        create_srv(std::ptr::null(), ptr, std::ptr::null(), handle);
        let [tag, i, generation] = record_at(handle).expect("recorded SRV");
        assert_eq!(tag, VIEW_TAG);
        assert!(view_live_at(i, generation));
        assert!(view_held_at(i, generation).is_some());

        // Drop refcount to 0 without calling forget yet (dying window): both must say not live.
        assert_eq!(crate::object::release(ptr), 0);
        if hold_views() {
            assert!(!view_live_at(i, generation));
            assert!(view_held_at(i, generation).is_none());
        }

        // Forget bumps generation: both must return false / None.
        forget(ptr as usize);
        assert!(!view_live_at(i, generation));
        assert!(view_held_at(i, generation).is_none());
    }

    /// CPU microbenchmark (ignored): models one v2.1-rc2 frame of `sync_heaps`
    /// scanning (620 dirty 64 KiB pages = 222 mirrored + 398 unmirrored, 5%
    /// changed slots on mirrored pages, 16 rounds/frame), comparing the legacy
    /// scan loop vs `VICTORY_HEAP_SYNC_TRIM=1` (`filter_mirrored_parts` +
    /// `changes_in_place_fast` + thread-local scratch + single fold).
    #[test]
    #[ignore]
    fn heap_sync_trim_frame_timing() {
        assert!(crate::safecopy::on());
        let page = crate::watch::PAGE;
        const TOTAL_PAGES: usize = 608; // 38 MiB title view heap (1,245,184 slots)
        const MIRRORED_SLOTS: u32 = 606_783; // 296 full pages + 575 slots on page 296
        const DIRTY_MIRRORED: usize = 222;
        const DIRTY_UNMIRRORED: usize = 398;
        let heap_bytes = TOTAL_PAGES * page;
        let mut title_raw = vec![0u8; heap_bytes + page];
        let align_off = (page - (title_raw.as_ptr() as usize % page)) % page;
        let title = &mut title_raw[align_off..align_off + heap_bytes];
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 7)) as u8;
        }
        let base_seen = title.to_vec();
        // Mutate 5% of slots across the first DIRTY_MIRRORED pages.
        for p in 0..DIRTY_MIRRORED {
            for s in (0..page / 32).step_by(20) {
                title[p * page + s * 32] ^= 0xFF;
            }
        }
        let start = title.as_ptr() as u64;
        let step = 32u64;
        // Build realistic dirty page list (222 mirrored + 398 unmirrored, repeating
        // across 16 rounds/frame just like v21rc2-heavy-counts).
        let mut taken = Vec::with_capacity(DIRTY_MIRRORED + DIRTY_UNMIRRORED);
        for i in 0..DIRTY_MIRRORED {
            let p = i % 297;
            taken.push((start as usize + p * page, start as usize + (p + 1) * page));
        }
        for i in 0..DIRTY_UNMIRRORED {
            let p = 297 + (i % (TOTAL_PAGES - 297));
            taken.push((start as usize + p * page, start as usize + (p + 1) * page));
        }

        let seen_len = MIRRORED_SLOTS as usize * 32;
        let mut seen = vec![0u8; seen_len];
        let mut measure = |trimmed: bool, iters: usize| -> (f64, u64, u64) {
            let mut best = f64::MAX;
            let mut last_pages = 0u64;
            let mut last_changed = 0u64;
            for _ in 0..iters {
                seen.copy_from_slice(&base_seen[..seen_len]);
                let t0 = std::time::Instant::now();
                let mut parts = Vec::new();
                if trimmed {
                    filter_mirrored_parts(taken.clone(), start, step, MIRRORED_SLOTS, &mut parts);
                } else {
                    for &(rf, re) in &taken {
                        let mut p = rf & !(page - 1);
                        while p < re {
                            parts.push((p.max(rf), (p + page).min(re)));
                            p += page;
                        }
                    }
                }
                let mut pages_done = 0u64;
                let mut changed_total = 0u64;
                if trimmed {
                    let mut changed = Vec::new();
                    let mut bits = Vec::new();
                    for &(from, to) in &parts {
                        let slots = changed_slots(from, to, start as usize, step, MIRRORED_SLOTS);
                        let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                        let lead = (start + first * step) as usize;
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        if count == 0 {
                            continue;
                        }
                        changed.clear();
                        bits.clear();
                        bits.resize((count as usize).div_ceil(64), 0);
                        // SAFETY: disjoint slices inside `title` and `seen`.
                        let ok = unsafe {
                            crate::safecopy::changed_fast(
                                lead as *const u8,
                                seen.as_mut_ptr().add(first as usize * 32),
                                count as usize,
                                &mut bits,
                            )
                        };
                        assert!(ok);
                        for (n, &w) in bits.iter().enumerate() {
                            let mut w = w;
                            while w != 0 {
                                changed.push(first as u32 + (n * 64) as u32 + w.trailing_zeros());
                                w &= w - 1;
                            }
                        }
                        pages_done += 1;
                        changed_total += changed.len() as u64;
                    }
                } else {
                    let found: Vec<std::sync::Mutex<(u64, u64)>> = parts.chunks(2).map(|_| Default::default()).collect();
                    for (n, chunk) in parts.chunks(2).enumerate() {
                        let mut changed = Vec::new();
                        let mut bits = Vec::new();
                        let mut lp = 0u64;
                        let mut lc = 0u64;
                        for &(from, to) in chunk {
                            let slots = changed_slots(from, to, start as usize, step, MIRRORED_SLOTS);
                            let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                            let lead = (start + first * step) as usize;
                            let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                            changed.clear();
                            if count > 0 {
                                bits.clear();
                                bits.resize((count as usize).div_ceil(64), 0);
                                // SAFETY: within `title` and `seen`.
                                let ok = unsafe {
                                    crate::safecopy::changed(
                                        lead as *const u8,
                                        seen.as_mut_ptr().add(first as usize * 32),
                                        count as usize,
                                        &mut bits,
                                    )
                                };
                                assert!(ok);
                                for (k, &w) in bits.iter().enumerate() {
                                    let mut w = w;
                                    while w != 0 {
                                        changed.push(first as u32 + (k * 64) as u32 + w.trailing_zeros());
                                        w &= w - 1;
                                    }
                                }
                            }
                            lp += 1;
                            lc += changed.len() as u64;
                        }
                        *found[n].lock().unwrap() = (lp, lc);
                    }
                    for m in found {
                        let (lp, lc) = m.into_inner().unwrap();
                        pages_done += lp;
                        changed_total += lc;
                    }
                }
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
                last_pages = pages_done;
                last_changed = changed_total;
            }
            (best, last_pages, last_changed)
        };
        let (old_ms, old_pages, old_changed) = measure(false, 8);
        let (new_ms, new_pages, new_changed) = measure(true, 8);
        assert_eq!(old_changed, new_changed);
        // Also time pure AVX2 scanner on the 222 mirrored pages (14 MiB, 5% changed): old `changed` vs `changed_fast`.
        let mut pure_bits = vec![0u64; (page / 32).div_ceil(64)];
        let mut pure = |fast: bool| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..8 {
                seen.copy_from_slice(&base_seen[..seen_len]);
                let t0 = std::time::Instant::now();
                for p in 0..DIRTY_MIRRORED {
                    pure_bits.fill(0);
                    let off = p * page;
                    // SAFETY: within `title` and `seen`.
                    let ok = unsafe {
                        if fast {
                            crate::safecopy::changed_fast(title.as_ptr().add(off), seen.as_mut_ptr().add(off), page / 32, &mut pure_bits)
                        } else {
                            crate::safecopy::changed(title.as_ptr().add(off), seen.as_mut_ptr().add(off), page / 32, &mut pure_bits)
                        }
                    };
                    assert!(ok);
                }
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            best
        };
        let scan_old_ms = pure(false);
        let scan_new_ms = pure(true);
        println!(
            "heap_sync_trim_frame_timing: old={old_ms:.3} ms ({old_pages} pages, {old_changed} changed), trim={new_ms:.3} ms ({new_pages} pages, {new_changed} changed), speedup={:.2}x ({:.1}% less)",
            old_ms / new_ms,
            (1.0 - new_ms / old_ms) * 100.0
        );
        println!(
            "heap_sync_trim_scan_only ({DIRTY_MIRRORED} mirrored pages / 14 MiB, 5% changed): changed={scan_old_ms:.3} ms, changed_fast={scan_new_ms:.3} ms, speedup={:.2}x ({:.1}% less)",
            scan_old_ms / scan_new_ms,
            (1.0 - scan_new_ms / scan_old_ms) * 100.0
        );
    }
}

#[cfg(all(test, windows))]
mod heap_sync_par_tests {
    use super::*;

    #[test]
    fn heap_sync_par_defaults_off_when_unset() {
        if std::env::var_os("VICTORY_HEAP_SYNC_PAR").is_none() {
            assert!(!heap_sync_par());
        }
    }

    #[test]
    fn sync_pool_threads_scales_with_machine() {
        assert_eq!(sync_pool_threads(1), 1);
        assert_eq!(sync_pool_threads(4), 4);
        assert_eq!(sync_pool_threads(6), 6);
        // 6 cores / 12 threads -> 6 (never below today's 6).
        assert_eq!(sync_pool_threads(12), 6);
        // 8 cores / 16 threads -> 8 (half of hardware threads).
        assert_eq!(sync_pool_threads(16), 8);
        // 12 cores / 24 threads -> 12; 16 cores / 32 threads -> 16.
        assert_eq!(sync_pool_threads(24), 12);
        assert_eq!(sync_pool_threads(32), 16);
        assert_eq!(sync_pool_threads(64), 16);
    }

    #[test]
    fn stripe_partitions_cover_mirrored_range_disjoint_and_page_aligned() {
        let page = crate::watch::PAGE as u64;
        let step = 32u64;
        let start = 0x10_0000_0000u64;
        let count = 1_245_184u32;
        let end = start + u64::from(count) * step;
        let mirrored = 606_783u32;

        // Zero mirrored slots -> empty.
        assert!(stripe_partitions(start, end, step, 0, 8).is_empty());

        // Capped game view heap (18.5 MiB -> 19 stripes) across 1, 2, 4, 8, 16 workers.
        let qend = mirrored_query_end(start, end, step, mirrored);
        for &w in &[1usize, 2, 4, 8, 16] {
            let parts = stripe_partitions(start, end, step, mirrored, w);
            assert!(!parts.is_empty());
            assert_eq!(parts[0].0 as u64, start);
            assert_eq!(parts.last().unwrap().1 as u64, qend);
            for pair in parts.windows(2) {
                assert_eq!(pair[0].1, pair[1].0, "gap or overlap at w={w}");
                assert_eq!(pair[0].1 as u64 % SYNC_STRIPE_BYTES, 0, "interior cut not stripe-aligned at w={w}");
                assert_eq!(pair[0].1 as u64 % page, 0, "interior cut not page-aligned at w={w}");
            }
            if w >= 7 {
                assert_eq!(parts.len(), 19, "19 x 1 MiB stripes on 18.5 MiB heap at w={w}");
            } else if w > 1 {
                assert!(parts.len() >= w, "expected at least {w} partitions at w={w}, got {}", parts.len());
            }
        }

        // Unaligned heap start spanning 4 MiB still covers exact [ustart, uqend) cleanly.
        let ustart = 0x20_0001_0020u64;
        let uend = ustart + 4 * SYNC_STRIPE_BYTES;
        let uparts = stripe_partitions(ustart, uend, step, (3 * SYNC_STRIPE_BYTES / step) as u32, 8);
        assert_eq!(uparts[0].0 as u64, ustart);
        assert_eq!(
            uparts.last().unwrap().1 as u64,
            mirrored_query_end(ustart, uend, step, (3 * SYNC_STRIPE_BYTES / step) as u32)
        );
        for pair in uparts.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
            assert_eq!(pair[0].1 as u64 % SYNC_STRIPE_BYTES, 0);
        }
    }

    #[test]
    fn parallel_tracked_take_and_scan_matches_serial_path() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert!(crate::safecopy::on());

        let page = crate::watch::PAGE;
        let total_pages = 320usize; // 20 MiB = 20 x 1 MiB stripes
        let len = total_pages * page;
        // Mirrored covers 197 full pages + 575 slots on boundary page 197 (mimicking 606,783 cap).
        let mirrored_slots = (197 * (page / 32) + 575) as u32;
        let seen_len = mirrored_slots as usize * 32;
        let step = 32u64;

        // Allocate two identical write-watched heaps: one driven serially, one in parallel.
        struct Mem(*mut u8);
        impl Mem {
            fn new(len: usize) -> Self {
                // SAFETY: fresh private write-watched reservation.
                let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
                assert!(!p.is_null());
                Self(p.cast())
            }
        }
        impl Drop for Mem {
            fn drop(&mut self) {
                // SAFETY: matches VirtualAlloc above.
                unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
            }
        }

        let mem_serial = Mem::new(len);
        let mem_par = Mem::new(len);
        // Pre-touch all committed 4 KiB pages before draining write-watch bits so
        // first-time demand-zero reads do not set fresh Windows write-watch bits.
        // SAFETY: `mem_serial` and `mem_par` each hold `len` writable bytes.
        unsafe {
            std::ptr::write_bytes(mem_serial.0, 0, len);
            std::ptr::write_bytes(mem_par.0, 0, len);
        }
        let s_start = mem_serial.0 as u64;
        let p_start = mem_par.0 as u64;
        let track_serial = crate::watch::track(s_start as usize, len, true).expect("track serial");
        let track_par = crate::watch::track(p_start as usize, len, true).expect("track par");

        // Drain initial dirty bits.
        let _ = track_serial.take(s_start as usize, s_start as usize + len);
        let qend_p = mirrored_query_end(p_start, p_start + len as u64, step, mirrored_slots);
        let _ = track_par.take(p_start as usize, qend_p as usize);

        let mut seen_serial = vec![0u8; seen_len];
        let mut seen_par = vec![0u8; seen_len];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as usize
        };

        for &workers in &[1usize, 2, 4, 8] {
            let pool = SyncPool::new("test-sync-par", workers, false);
            let partitions = stripe_partitions(p_start, p_start + len as u64, step, mirrored_slots, workers);
            for round in 0..3u32 {
                // Dirty ~40 mirrored pages (including boundary page 197) + ~20 unmirrored tail pages identically in both heaps.
                for _ in 0..60 {
                    let pg = if next() % 3 == 0 {
                        198 + (next() % (total_pages - 198))
                    } else {
                        next() % 198
                    };
                    let writes = 1 + (next() % 12);
                    for _ in 0..writes {
                        let slot_in_page = next() % (page / 32);
                        let off = pg * page + slot_in_page * 32;
                        let val = ((round as usize).wrapping_mul(131) ^ next()) as u32;
                        // SAFETY: inside both allocated heaps.
                        unsafe {
                            *(mem_serial.0.add(off) as *mut u32) = val;
                            *(mem_par.0.add(off) as *mut u32) = val;
                        }
                    }
                }
                // Also explicitly touch boundary page 197 both below and above slot 575.
                // SAFETY: inside page 197.
                unsafe {
                    let below = 197 * page + 574 * 32;
                    let above = 197 * page + 576 * 32;
                    *(mem_serial.0.add(below) as *mut u32) = 0x1000 + round;
                    *(mem_par.0.add(below) as *mut u32) = 0x1000 + round;
                    *(mem_serial.0.add(above) as *mut u32) = 0x2000 + round;
                    *(mem_par.0.add(above) as *mut u32) = 0x2000 + round;
                }

                // 1. Serial baseline (unclamped `take` + 1-thread `safecopy::changed`).
                let taken_s = track_serial.take(s_start as usize, s_start as usize + len);
                let mut changed_serial = Vec::new();
                let mut bits = Vec::new();
                for (rf, re) in taken_s {
                    let mut pg = rf & !(page - 1);
                    while pg < re {
                        let (from, to) = (pg.max(rf), (pg + page).min(re));
                        let slots = changed_slots(from, to, s_start as usize, step, mirrored_slots);
                        let first = ((from - s_start as usize) as u64).div_ceil(step).max(slots.start);
                        let lead = (s_start + first * step) as usize;
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        if count > 0 {
                            bits.clear();
                            bits.resize((count as usize).div_ceil(64), 0);
                            // SAFETY: within `mem_serial` and `seen_serial`.
                            let ok = unsafe {
                                crate::safecopy::changed(
                                    lead as *const u8,
                                    seen_serial.as_mut_ptr().add(first as usize * 32),
                                    count as usize,
                                    &mut bits,
                                )
                            };
                            assert!(ok);
                            for (k, &w) in bits.iter().enumerate() {
                                let mut w = w;
                                while w != 0 {
                                    changed_serial.push(first as u32 + (k * 64) as u32 + w.trailing_zeros());
                                    w &= w - 1;
                                }
                            }
                        }
                        pg += page;
                    }
                }
                changed_serial.sort_unstable();

                // 2. Parallel stripe-partitioned `take` + `safecopy::changed_fast` on `SyncPool`.
                let seen_ptr = seen_par.as_mut_ptr() as usize;
                let changed_par = std::sync::Mutex::new(Vec::<u32>::new());
                pool.each(partitions.len(), &|job| {
                    let (sub_from, sub_to) = partitions[job];
                    let taken = track_par.take(sub_from, sub_to);
                    if taken.is_empty() {
                        return;
                    }
                    let mut local_parts = Vec::new();
                    filter_mirrored_parts(taken, p_start, step, mirrored_slots, &mut local_parts);
                    let mut local_changed = Vec::new();
                    let mut local_bits = Vec::new();
                    for (from, to) in local_parts {
                        let slots = changed_slots(from, to, p_start as usize, step, mirrored_slots);
                        let first = ((from - p_start as usize) as u64).div_ceil(step).max(slots.start);
                        let lead = (p_start + first * step) as usize;
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        if count == 0 {
                            continue;
                        }
                        local_bits.clear();
                        local_bits.resize((count as usize).div_ceil(64), 0);
                        // SAFETY: disjoint 1 MiB stripes own disjoint slices of `seen_par`.
                        let ok = unsafe {
                            crate::safecopy::changed_fast(
                                lead as *const u8,
                                (seen_ptr as *mut u8).add(first as usize * 32),
                                count as usize,
                                &mut local_bits,
                            )
                        };
                        assert!(ok);
                        for (k, &w) in local_bits.iter().enumerate() {
                            let mut w = w;
                            while w != 0 {
                                local_changed.push(first as u32 + (k * 64) as u32 + w.trailing_zeros());
                                w &= w - 1;
                            }
                        }
                    }
                    if !local_changed.is_empty() {
                        changed_par.lock().unwrap().extend(local_changed);
                    }
                });
                let mut changed_par = changed_par.into_inner().unwrap();
                changed_par.sort_unstable();

                assert_eq!(changed_par, changed_serial, "changed slots mismatch at workers={workers} round={round}");
                assert_eq!(seen_par, seen_serial, "seen bytes mismatch at workers={workers} round={round}");

                // Next take with zero writes must be completely empty across every partition (no sticky boundary page).
                for &(sub_from, sub_to) in &partitions {
                    assert!(
                        track_par.take(sub_from, sub_to).is_empty(),
                        "sticky dirty page in partition {sub_from:#x}..{sub_to:#x} at workers={workers}"
                    );
                }
            }
        }
    }

    /// Multicore scaling benchmark (ignored): measures real `Tracked::take` +
    /// `changed_fast` + inline/overflow mirror scaling across 1, 2, 4, and 8
    /// workers on a real 20 MiB `MEM_WRITE_WATCH` heap with 222 dirty mirrored
    /// pages (5% changed slots) + 98 unmirrored tail pages per frame.
    #[test]
    #[ignore]
    fn heap_sync_par_scaling_timing() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert!(crate::safecopy::on());

        let page = crate::watch::PAGE;
        const TOTAL_PAGES: usize = 320; // 20 MiB = 20 x 1 MiB stripes
        const DIRTY_MIRRORED: usize = 222;
        const MIRRORED_SLOTS: u32 = (DIRTY_MIRRORED * (65536 / 32)) as u32; // 454,656 mirrored slots
        let len = TOTAL_PAGES * page;
        let seen_len = MIRRORED_SLOTS as usize * 32;
        let step = 32u64;

        // SAFETY: private write-watched allocation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        struct Guard(*mut u8);
        impl Drop for Guard {
            fn drop(&mut self) {
                // SAFETY: matches VirtualAlloc above.
                unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base);
        // Pre-touch all 4 KiB pages so demand-zero reads do not pollute write-watch bits.
        // SAFETY: `base` holds `len` writable bytes.
        unsafe { std::ptr::write_bytes(base, 0, len) };
        let start = base as u64;
        let end = start + len as u64;
        let tracked = crate::watch::track(start as usize, len, true).expect("track bench");
        let _ = tracked.take(start as usize, end as usize);

        let mut seen = vec![0u8; seen_len];
        let mut iter_val = 1u32;

        let dirty_heap = |val: u32| {
            // Dirty all 222 mirrored pages (5% of slots changed = ~22,732 slots) + 98 unmirrored tail pages.
            for p in 0..DIRTY_MIRRORED {
                for s in (0..page / 32).step_by(20) {
                    // SAFETY: inside `base..base+len`.
                    unsafe { *(base.add(p * page + s * 32) as *mut u32) = val };
                }
            }
            for p in DIRTY_MIRRORED..TOTAL_PAGES {
                // SAFETY: inside `base..base+len`.
                unsafe { *(base.add(p * page) as *mut u32) = val };
            }
        };

        // Simulate realistic mirror work per mirrored slot (~5,200 slots/frame, ~400 ns/slot -> ~2 ms serial).
        let sim_mirror = |index: u32| -> u64 {
            let mut x = u64::from(index) ^ 0x9e37_79b9_7f4a_7c15;
            for _ in 0..320 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            }
            std::hint::black_box(x)
        };

        for &with_mirror in &[false, true] {
            let label = if with_mirror { "ask+scan+mirror" } else { "ask+scan_only  " };
            // Also time unclamped serial baseline (all 320 pages, 1 thread, `safecopy::changed`).
            let mut serial_best = f64::MAX;
            for _ in 0..6 {
                iter_val = iter_val.wrapping_add(1);
                dirty_heap(iter_val);
                let mut local_bits = Vec::new();
                let t0 = std::time::Instant::now();
                let taken = tracked.take(start as usize, end as usize);
                for (rf, re) in taken {
                    let mut pg = rf & !(page - 1);
                    while pg < re {
                        let (from, to) = (pg.max(rf), (pg + page).min(re));
                        let slots = changed_slots(from, to, start as usize, step, MIRRORED_SLOTS);
                        let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                        let lead = (start + first * step) as usize;
                        let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                        if count > 0 {
                            local_bits.clear();
                            local_bits.resize((count as usize).div_ceil(64), 0);
                            // SAFETY: within `base` and `seen`.
                            let ok = unsafe {
                                crate::safecopy::changed(
                                    lead as *const u8,
                                    seen.as_mut_ptr().add(first as usize * 32),
                                    count as usize,
                                    &mut local_bits,
                                )
                            };
                            assert!(ok);
                            if with_mirror {
                                for (k, &w) in local_bits.iter().enumerate() {
                                    let mut w = w;
                                    while w != 0 {
                                        let idx = first as u32 + (k * 64) as u32 + w.trailing_zeros();
                                        w &= w - 1;
                                        if idx % 4 == 0 {
                                            sim_mirror(idx);
                                        }
                                    }
                                }
                            }
                        }
                        pg += page;
                    }
                }
                serial_best = serial_best.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let mut results: Vec<(usize, f64)> = Vec::new();
            for &workers in &[1usize, 2, 4, 8] {
                let pool = SyncPool::new("bench-sync-par", workers, false);
                let partitions = stripe_partitions(start, end, step, MIRRORED_SLOTS, workers.max(2));
                let mut best = f64::MAX;
                for _ in 0..6 {
                    iter_val = iter_val.wrapping_add(1);
                    dirty_heap(iter_val);
                    let seen_ptr = seen.as_mut_ptr() as usize;
                    let overflow = std::sync::Mutex::new(Vec::<u32>::new());
                    let t0 = std::time::Instant::now();
                    pool.each(partitions.len(), &|job| {
                        let (sub_from, sub_to) = partitions[job];
                        let taken = tracked.take(sub_from, sub_to);
                        if taken.is_empty() {
                            return;
                        }
                        let mut local_parts = Vec::new();
                        filter_mirrored_parts(taken, start, step, MIRRORED_SLOTS, &mut local_parts);
                        let mut local_bits = Vec::new();
                        let mut local_overflow = Vec::new();
                        let mut inline_done = 0usize;
                        for (from, to) in local_parts {
                            let slots = changed_slots(from, to, start as usize, step, MIRRORED_SLOTS);
                            let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                            let lead = (start + first * step) as usize;
                            let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                            if count == 0 {
                                continue;
                            }
                            local_bits.clear();
                            local_bits.resize((count as usize).div_ceil(64), 0);
                            // SAFETY: disjoint stripes own disjoint slices of `seen`.
                            let ok = unsafe {
                                crate::safecopy::changed_fast(
                                    lead as *const u8,
                                    (seen_ptr as *mut u8).add(first as usize * 32),
                                    count as usize,
                                    &mut local_bits,
                                )
                            };
                            assert!(ok);
                            if with_mirror {
                                for (k, &w) in local_bits.iter().enumerate() {
                                    let mut w = w;
                                    while w != 0 {
                                        let idx = first as u32 + (k * 64) as u32 + w.trailing_zeros();
                                        w &= w - 1;
                                        // ~23% of changed slots need host.mirror (~5,200 of 22,732/frame).
                                        if idx % 4 == 0 {
                                            if inline_done < INLINE_MIRROR_CAP {
                                                sim_mirror(idx);
                                                inline_done += 1;
                                            } else {
                                                local_overflow.push(idx);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !local_overflow.is_empty() {
                            overflow.lock().unwrap().extend(local_overflow);
                        }
                    });
                    let overflow = overflow.into_inner().unwrap();
                    if !overflow.is_empty() {
                        pool.each(overflow.len().div_ceil(64), &|n| {
                            for &idx in overflow.chunks(64).nth(n).unwrap_or_default() {
                                sim_mirror(idx);
                            }
                        });
                    }
                    best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
                }
                results.push((workers, best));
            }
            let base_ms = results[0].1;
            let parts: Vec<String> = results
                .iter()
                .map(|&(w, ms)| format!("{w}w={ms:.3}ms ({:.2}x)", base_ms / ms))
                .collect();
            println!(
                "heap_sync_par_scaling_timing [{label}]: serial_unclamped={serial_best:.3}ms | {}",
                parts.join(", ")
            );
        }
    }

    /// Written ranges become parts of whole records, each record touched in
    /// exactly one part, none across a watch page unless it is one record
    /// (`VICTORY_DESC_PAGE_BOUNDARY=1`; FoxHound #504 / Darner `7a2c516`).
    #[cfg(windows)]
    #[test]
    fn dirty_parts_cover_only_touched_records_once() {
        let page = crate::watch::PAGE;
        for step in [16usize, 32] {
            for offset in [0usize, 1, 8, step - 1] {
                let start = page - offset;
                let count = page / step + 3;
                let end = start + count * step;
                let dirty = vec![
                    (end - 1, end + 1),
                    (start + 1, start + 2),
                    (start + 5, start + 8),
                    (2 * page - 1, 2 * page + 1),
                ];
                let expected: Vec<_> = (0..count)
                    .filter(|i| dirty.iter().any(|&(a, b)| a < start + (i + 1) * step && start + i * step < b))
                    .collect();
                let mut seen = Vec::new();
                for (a, b) in sync_record_parts(dirty, start, step as u64, count as u32) {
                    assert_eq!(((a - start) % step, (b - start) % step), (0, 0));
                    assert!(a / page == (b - 1) / page || b - a == step);
                    seen.extend((a - start) / step..(b - start) / step);
                }
                assert_eq!(seen, expected);
            }
        }
    }

    #[test]
    fn ram_tex_deep_ownerless_cap_respects_cache_diet_and_explicit_override() {
        assert_eq!(super::ownerless_cap_from(None, false), 1 << 20);
        assert_eq!(super::ownerless_cap_from(None, true), 1 << 17);
        assert_eq!(super::ownerless_cap_from(Some("50000"), true), 50_000);
        assert_eq!(super::ownerless_cap_from(Some("0"), true), 0);
        assert_eq!(super::ownerless_cap_from(Some("bad"), true), 1 << 17);
    }
}

#[cfg(all(test, windows))]
mod texflicker_sync_split_tests {
    use super::*;

    #[test]
    fn texflicker_sync_split_heap_sync_defaults_off_when_unset() {
        assert!(!split_heap_sync());
    }

    #[test]
    fn texflicker_sync_split_gate_blocks_future_rounds_until_sender_advances() {
        // Ungated legacy behavior advances 1 round at a time regardless of `allowed`.
        assert_eq!(split_gate_target(10, 9, 9, false), Some(10));
        assert_eq!(split_gate_target(14, 10, 10, false), Some(11));
        assert_eq!(split_gate_target(10, 10, 10, false), None);

        // Gated: head unsent submission needs round 10 -> runs round 10.
        assert_eq!(split_gate_target(10, 9, 10, true), Some(10));
        // Submissions N+1..N+4 ask for rounds 11..14 while N (round 10) is unsent: blocked!
        assert_eq!(split_gate_target(14, 10, 10, true), None);
        // Sender finishes N and advances gate to N+1 (round 12, skipping discarded 11):
        // coalesces cleanly to 12 and stops strictly at 12 (never running 13 or 14).
        assert_eq!(split_gate_target(14, 10, 12, true), Some(12));
        assert_eq!(split_gate_target(14, 12, 12, true), None);
        // Queue drains (allowed = u64::MAX): remaining rounds run immediately.
        assert_eq!(split_gate_target(14, 12, u64::MAX, true), Some(14));
        assert_eq!(split_gate_target(14, 14, u64::MAX, true), None);
    }

    #[test]
    fn split_heap_sync_precompleted_round_preserves_gate_instead_of_leaking_u64_max() {
        // When `SYNC_DONE >= mark`, `begin_sync_heaps_after` returns `Some(mark)`
        // (not `None` -> `u64::MAX`), so `allowed = mark <= done` continues to
        // gate future rounds (`asked > done`) until `victory-send` executes the
        // pre-completed head submission.
        let handle = SyncedHeaps(Some(10));
        let gate = handle.round().unwrap_or(u64::MAX);
        assert_eq!(gate, 10, "pre-completed round must preserve finite gate mark");
        assert_eq!(split_gate_target(14, 10, gate, true), None);
        assert_eq!(split_gate_target(14, 12, gate, true), None);
        // Prevent `Drop` from waiting on the real `SYNC_ROUNDS` condvar in unit tests.
        std::mem::forget(handle);
    }

    #[test]
    fn ihf_shader_heap_bounds_reject_matches_scan_and_beats_rwlock() {
        let heaps = vec![
            (0x2_0000_0000u64, 0x2_0400_0000u64, 1usize),
            (0x2_1000_0000u64, 0x2_1010_0000u64, 2usize),
        ];
        let min_start = heaps.iter().map(|h| h.0).min().unwrap();
        let max_end = heaps.iter().map(|h| h.1).max().unwrap();
        let probes: &[(u64, u64)] = &[
            (0x1_0000_0000, 0x1000),
            (0x1_ffff_f000, 0x1000), // ends right at min_start
            (0x1_ffff_f000, 0x2000), // straddles min_start
            (0x2_0200_0000, 0x40),   // inside heap 1
            (0x2_0800_0000, 0x1000), // gap between heaps
            (0x2_1000_0000, 0x10),   // inside heap 2
            (0x2_1010_0000, 0x100),  // starts right at max_end
            (0x5_0000_0000, 0x4000), // well past max_end
        ];
        for &(from, len) in probes {
            let to = from.saturating_add(len);
            let exact = heaps.iter().any(|&(s, e, _)| from < e && s < to);
            let fast = !(to <= min_start || from >= max_end)
                && heaps.iter().any(|&(s, e, _)| from < e && s < to);
            assert_eq!(fast, exact, "probe {from:#x}+{len:#x}");
        }

        // Microbenchmark: 100,000 non-heap copy checks (RwLock::read vs 2 atomic loads).
        let lock = std::sync::RwLock::new(heaps);
        let bounds = [
            std::sync::atomic::AtomicU64::new(min_start),
            std::sync::atomic::AtomicU64::new(max_end),
        ];
        let t0 = std::time::Instant::now();
        let mut h0 = 0u64;
        for i in 0..100_000u64 {
            let from = std::hint::black_box(0x1_0000_0000 + i * 64);
            let to = from + 64;
            let hit = lock.read().unwrap().iter().any(|&(s, e, _)| from < e && s < to);
            h0 += u64::from(hit);
        }
        let rw_ns = t0.elapsed().as_nanos();

        let t1 = std::time::Instant::now();
        let mut h1 = 0u64;
        for i in 0..100_000u64 {
            let from = std::hint::black_box(0x1_0000_0000 + i * 64);
            let to = from + 64;
            let b = std::hint::black_box(&bounds);
            let hit = !(to <= b[0].load(std::sync::atomic::Ordering::Acquire)
                || from >= b[1].load(std::sync::atomic::Ordering::Acquire))
                && lock.read().unwrap().iter().any(|&(s, e, _)| from < e && s < to);
            h1 += u64::from(hit);
        }
        let fast_ns = t1.elapsed().as_nanos();
        assert_eq!(std::hint::black_box(h0), std::hint::black_box(h1));
        eprintln!(
            "in_shader_heap microbench (100k non-heap copies): rwlock={:.2} us, atomic_bounds={:.2} us ({:.2}x)",
            rw_ns as f64 / 1e3,
            fast_ns as f64 / 1e3,
            rw_ns as f64 / fast_ns.max(1) as f64
        );
    }
}

#[cfg(test)]
mod cpu_list_refresh_views {
    use super::StripedRwLock;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    #[test]
    fn striped_rwlock_concurrent_correctness() {
        for striped in [false, true] {
            let lock = Arc::new(StripedRwLock::new(Vec::<u64>::new()));
            let done = Arc::new(AtomicBool::new(false));
            let reads = Arc::new(AtomicU64::new(0));
            std::thread::scope(|s| {
                for w in 0..2u64 {
                    let lock = Arc::clone(&lock);
                    s.spawn(move || {
                        for i in 0..400u64 {
                            let mut g = lock.write_lock(striped, |_| {});
                            let next = g.len() as u64;
                            g.push(next + w * 0);
                            if i % 50 == 0 {
                                std::thread::yield_now();
                            }
                        }
                    });
                }
                let done_r = Arc::clone(&done);
                let mut reader_handles = Vec::new();
                for _ in 0..8 {
                    let lock = Arc::clone(&lock);
                    let done_r = Arc::clone(&done_r);
                    let reads = Arc::clone(&reads);
                    reader_handles.push(s.spawn(move || {
                        let mut local = 0u64;
                        while !done_r.load(Ordering::Acquire) || local < 500 {
                            let g = lock.read_lock(striped, |_| {});
                            let n = g.len();
                            if n > 0 {
                                assert_eq!(g[0], 0);
                                assert_eq!(g[n - 1], (n - 1) as u64);
                            }
                            local += 1;
                            if n >= 800 {
                                break;
                            }
                        }
                        reads.fetch_add(local, Ordering::Relaxed);
                    }));
                }
                // Let writers complete inside scope; signal readers once final length reached.
                while lock.read_lock(striped, |_| {}).len() < 800 {
                    std::thread::yield_now();
                }
                done.store(true, Ordering::Release);
                for h in reader_handles {
                    h.join().unwrap();
                }
            });
            assert_eq!(lock.read_lock(striped, |_| {}).len(), 800);
            assert!(reads.load(Ordering::Relaxed) >= 4_000);
        }
    }

    #[test]
    fn striped_rwlock_vs_legacy_12w_bench() {
        // Realistic HEAVY profile: 12 worker threads performing 100,000 total
        // `VIEWS` reads per frame (8,333 reads/thread/frame).
        const WORKERS: usize = 12;
        const READS_PER_THREAD_PER_FRAME: usize = 8_334;
        const FRAMES: usize = 30;
        let lock = Arc::new(StripedRwLock::new((0u64..4096).collect::<Vec<u64>>()));

        let run = |striped: bool| -> f64 {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for w in 0..WORKERS {
                    let lock = Arc::clone(&lock);
                    s.spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..FRAMES {
                            for k in 0..READS_PER_THREAD_PER_FRAME {
                                let g = lock.read_lock(striped, |_| {});
                                acc = acc.wrapping_add(g[(w * 131 + k) & 4095]);
                            }
                        }
                        std::hint::black_box(acc);
                    });
                }
            });
            t0.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64
        };

        let legacy_ms = run(false);
        let striped_ms = run(true);
        let speedup = legacy_ms / striped_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh views_rwlock_12w (100k reads/f): legacy={legacy_ms:.3} ms/f, striped={striped_ms:.3} ms/f ({speedup:.2}x speedup)"
        );
        assert!(striped_ms < legacy_ms, "expected StripedRwLock ({striped_ms:.3} ms/f) < legacy ({legacy_ms:.3} ms/f)");
    }
}
