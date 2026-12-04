//! Lock-free dynamic descriptor slot tracking (`VICTORY_KEEP_REF_LOCAL=1`).
//!
//! Dynamic descriptor slots (`index >= HostHeap::count`) are written ~50,000
//! times per frame across the 12 `victory-list-*` worker threads. Under the
//! default path each write locks a per-slot `Mutex<Option<ID3D12Resource>>`,
//! clones the COM resource (`AddRef`), and pushes every displaced resource
//! individually onto the global retirement channel.
//!
//! With `VICTORY_KEEP_REF_LOCAL=1`:
//! - Each dynamic slot stores its current COM pointer in a single `AtomicUsize`
//!   (LSB bit 0 reserved as a rare reader pin for `kept_in` crash dumps/tests).
//! - Each `HostHeap` keeps a 64-shard `DynamicRefTable` holding at most one COM
//!   reference per distinct live resource alongside its signed slot refcount.
//! - Each list worker buffers `(raw -> (delta, Option<ID3D12Resource>))` in a
//!   thread-local `KeepRefLocal` map (skipping `AddRef` for resources already
//!   seen in the same list) and flushes once per translated chunk/list via
//!   [`KeepRefScope`], retiring any resources whose heap-wide dynamic refcount
//!   reaches zero in a single [`crate::host::retire_resources`] batch.
//!
//! Lifetime invariant at every instant `t` for every resource `R`:
//!   `table[R].count + sum_w(local_w.delta[R]) == #{dynamic slots s | slot[s] == R}`.
//! Whenever `#slots(R) > 0`, either `table[R].count > 0` (holding a live COM
//! ref) or some worker has `local_w.delta[R] > 0` (holding a live COM ref).
//! A resource is only retired once its last dynamic slot is displaced, at a
//! fence `>=` the displacement point.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::AddressHash;

/// Off-by-default switch enabling lock-free dynamic slot tracking and per-list
/// batched `keep_ref` / retirement flushes (`VICTORY_KEEP_REF_LOCAL=1`).
pub(crate) fn keep_ref_local_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_REF_LOCAL").is_some_and(|v| v == "1"))
}

/// LSB pin bit held briefly by [`clone_slot`] (`kept_in`) so a writer cannot
/// displace the raw pointer while it is being cloned.
const READER_BIT: usize = 1;

/// Number of cache-line-aligned shards in [`DynamicRefTable`].
/// 32 shards keeps contention negligible across 8-12 list workers while
/// halving per-flush shard lock acquisitions compared to 64 shards.
const REF_SHARDS: usize = 32;

/// Eagerly flush the thread-local map if a single chunk touches this many
/// distinct resources, keeping per-worker retained references bounded.
const LOCAL_FLUSH_CAP: usize = 1024;

#[inline]
fn shard_index(raw: usize) -> usize {
    let mixed = raw.wrapping_mul(0x9E37_79B9_7F4A_7C15usize);
    (mixed >> (usize::BITS - 5)) & (REF_SHARDS - 1)
}

/// Trait abstracting `ID3D12Resource` so unit tests can prove lifetime,
/// leak-freedom, and contention properties without requiring a D3D12 device.
pub(super) trait KeepResource: Clone + Send + 'static {
    fn as_raw_id(&self) -> usize;

    /// Borrows and clones the live resource identified by `raw`.
    ///
    /// # Safety
    /// Caller must hold [`READER_BIT`] on a dynamic slot whose value is `raw`,
    /// guaranteeing `#slots(raw) >= 1` and therefore a live reference exists in
    /// [`DynamicRefTable`] or an active worker local buffer.
    unsafe fn clone_from_raw(raw: usize) -> Self;
}

impl KeepResource for ID3D12Resource {
    #[inline]
    fn as_raw_id(&self) -> usize {
        use windows::core::Interface;
        self.as_raw() as usize
    }

    #[inline]
    unsafe fn clone_from_raw(raw: usize) -> Self {
        use windows::core::Interface;
        // SAFETY: see trait contract.
        let borrowed = ManuallyDrop::new(unsafe {
            ID3D12Resource::from_raw(raw as *mut core::ffi::c_void)
        });
        (*borrowed).clone()
    }
}

/// Reads the current raw resource identifier of a dynamic slot without locking.
#[inline]
pub(super) fn load_raw(slot: &AtomicUsize) -> usize {
    slot.load(Ordering::Acquire) & !READER_BIT
}

/// Atomically replaces a dynamic slot's raw pointer with `new_raw`, waiting
/// only if a rare [`clone_slot`] reader currently holds [`READER_BIT`].
/// Returns the previous raw pointer (with [`READER_BIT`] clear).
#[inline]
pub(super) fn swap_slot(slot: &AtomicUsize, new_raw: usize) -> usize {
    debug_assert_eq!(new_raw & READER_BIT, 0, "resource pointer must be aligned");
    let mut cur = slot.load(Ordering::Acquire);
    loop {
        if cur & READER_BIT != 0 {
            std::hint::spin_loop();
            cur = slot.load(Ordering::Acquire);
            continue;
        }
        if cur == new_raw {
            return cur;
        }
        match slot.compare_exchange_weak(cur, new_raw, Ordering::AcqRel, Ordering::Acquire) {
            Ok(old) => return old,
            Err(actual) => cur = actual,
        }
    }
}

/// RAII guard clearing [`READER_BIT`] even if cloning were ever to unwind.
struct ReaderPin<'a>(&'a AtomicUsize);

impl Drop for ReaderPin<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_and(!READER_BIT, Ordering::Release);
    }
}

/// Clones the resource currently held by a dynamic slot (`HostHeap::kept_in`).
/// Only called on device-removed diagnostics and tests.
pub(super) fn clone_slot<R: KeepResource>(slot: &AtomicUsize) -> Option<R> {
    let mut cur = slot.load(Ordering::Acquire);
    loop {
        if cur & READER_BIT != 0 {
            std::hint::spin_loop();
            cur = slot.load(Ordering::Acquire);
            continue;
        }
        if cur == 0 {
            return None;
        }
        match slot.compare_exchange_weak(cur, cur | READER_BIT, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                let _pin = ReaderPin(slot);
                // SAFETY: `_pin` holds `READER_BIT` on `slot`, pinning `cur`
                // so `#slots(cur) >= 1` for the entire clone.
                return Some(unsafe { R::clone_from_raw(cur) });
            }
            Err(actual) => cur = actual,
        }
    }
}

struct HeldEntry<R> {
    count: i64,
    res: Option<R>,
}

#[repr(align(64))]
struct RefShard<R> {
    entries: Mutex<HashMap<usize, HeldEntry<R>, BuildHasherDefault<AddressHash>>>,
}

impl<R> RefShard<R> {
    fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::with_hasher(BuildHasherDefault::default())),
        }
    }
}

/// Sharded heap-wide reference table for dynamic descriptor slots.
///
/// Holds at most one reference per distinct resource currently pointed to by
/// any dynamic slot of its owning `HostHeap`, with a signed reference count so
/// even out-of-order concurrent flushes converge without leaks or early frees.
pub(super) struct DynamicRefTable<R: KeepResource = ID3D12Resource> {
    shards: Box<[RefShard<R>]>,
}

impl<R: KeepResource> DynamicRefTable<R> {
    pub(super) fn new() -> Self {
        let shards = (0..REF_SHARDS).map(|_| RefShard::new()).collect();
        Self { shards }
    }

    #[inline]
    fn apply_in_shard(
        map: &mut HashMap<usize, HeldEntry<R>, BuildHasherDefault<AddressHash>>,
        raw: usize,
        delta: i64,
        mut maybe_res: Option<R>,
        to_retire: &mut Vec<R>,
        to_drop: &mut Vec<R>,
    ) {
        use std::collections::hash_map::Entry;
        match map.entry(raw) {
            Entry::Occupied(mut occ) => {
                let entry = occ.get_mut();
                entry.count += delta;
                if entry.count > 0 {
                    if entry.res.is_none() {
                        debug_assert!(maybe_res.is_some(), "positive count requires a live resource");
                        entry.res = maybe_res.take();
                    } else if let Some(extra) = maybe_res.take() {
                        to_drop.push(extra);
                    }
                } else if entry.count == 0 {
                    let old = occ.remove().res;
                    match (old, maybe_res.take()) {
                        (Some(r), Some(extra)) => {
                            to_retire.push(r);
                            to_drop.push(extra);
                        }
                        (Some(r), None) | (None, Some(r)) => {
                            to_retire.push(r);
                        }
                        (None, None) => {}
                    }
                } else {
                    if let Some(old) = entry.res.take() {
                        to_retire.push(old);
                    }
                    if let Some(extra) = maybe_res.take() {
                        to_retire.push(extra);
                    }
                }
            }
            Entry::Vacant(vac) => {
                if delta > 0 {
                    debug_assert!(maybe_res.is_some(), "positive delta requires a live resource");
                    vac.insert(HeldEntry { count: delta, res: maybe_res.take() });
                } else if delta == 0 {
                    // Written and displaced within the same batch while no other
                    // slot held it: must still retire past the current fence.
                    if let Some(r) = maybe_res.take() {
                        to_retire.push(r);
                    }
                } else {
                    vac.insert(HeldEntry { count: delta, res: None });
                    if let Some(r) = maybe_res.take() {
                        to_retire.push(r);
                    }
                }
            }
        }
    }

    /// Applies one `(raw, delta, maybe_res)` directly to its shard.
    pub(super) fn apply_one(
        &self,
        raw: usize,
        delta: i64,
        maybe_res: Option<R>,
        to_retire: &mut Vec<R>,
        to_drop: &mut Vec<R>,
        measure_counts: bool,
    ) {
        let shard = &self.shards[shard_index(raw)];
        let start = measure_counts.then(std::time::Instant::now);
        let mut map = shard.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(start) = start {
            crate::cpu_counts::kept_wait(Some(start.elapsed()));
        }
        Self::apply_in_shard(&mut map, raw, delta, maybe_res, to_retire, to_drop);
    }

    /// Applies a batch of `(shard, raw, delta, maybe_res)` entries, locking
    /// each touched shard at most once.
    pub(super) fn apply_batch(
        &self,
        items: &mut Vec<(u8, usize, i64, Option<R>)>,
        to_retire: &mut Vec<R>,
        to_drop: &mut Vec<R>,
        measure_counts: bool,
    ) {
        if items.is_empty() {
            return;
        }
        if items.len() > 8 {
            items.sort_unstable_by_key(|e| e.0);
        }
        let mut i = 0;
        let len = items.len();
        while i < len {
            let s = items[i].0 as usize;
            let mut end = i + 1;
            while end < len && items[end].0 as usize == s {
                end += 1;
            }
            let shard = &self.shards[s];
            let start = measure_counts.then(std::time::Instant::now);
            let mut map = shard.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(start) = start {
                crate::cpu_counts::kept_wait(Some(start.elapsed()));
            }
            for item in &mut items[i..end] {
                Self::apply_in_shard(
                    &mut map,
                    item.1,
                    item.2,
                    item.3.take(),
                    to_retire,
                    to_drop,
                );
            }
            drop(map);
            i = end;
        }
        items.clear();
    }

    /// Applies a map of decrements (from `HostHeap::release(..., true)`),
    /// collecting resources whose heap-wide dynamic refcount reaches zero.
    pub(super) fn apply_release_deltas(
        &self,
        deltas: HashMap<usize, i64, BuildHasherDefault<AddressHash>>,
        to_retire: &mut Vec<R>,
    ) {
        if deltas.is_empty() {
            return;
        }
        let mut items: Vec<(u8, usize, i64, Option<R>)> = deltas
            .into_iter()
            .map(|(raw, delta)| (shard_index(raw) as u8, raw, delta, None))
            .collect();
        let mut to_drop = Vec::new();
        self.apply_batch(&mut items, to_retire, &mut to_drop, false);
        drop(to_drop);
    }

    #[cfg(test)]
    pub(super) fn entry_count(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.entries.lock().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn count_of(&self, raw: usize) -> i64 {
        let shard = &self.shards[shard_index(raw)];
        shard
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&raw)
            .map_or(0, |e| e.count)
    }
}

struct LocalEntry<R> {
    delta: i64,
    res: Option<R>,
}

impl<R> Default for LocalEntry<R> {
    fn default() -> Self {
        Self { delta: 0, res: None }
    }
}

/// Per-worker local accumulator flushed once per translated list chunk (or
/// whenever [`LOCAL_FLUSH_CAP`] distinct resources are reached).
pub(super) struct LocalBuffer<R: KeepResource> {
    heap_id: u64,
    table: Option<Arc<DynamicRefTable<R>>>,
    entries: HashMap<usize, LocalEntry<R>, BuildHasherDefault<AddressHash>>,
    scratch: Vec<(u8, usize, i64, Option<R>)>,
    to_drop: Vec<R>,
}

impl<R: KeepResource> LocalBuffer<R> {
    pub(super) fn new() -> Self {
        Self {
            heap_id: 0,
            table: None,
            entries: HashMap::with_capacity_and_hasher(128, BuildHasherDefault::default()),
            scratch: Vec::with_capacity(128),
            to_drop: Vec::with_capacity(64),
        }
    }

    /// Switches target heap if needed (flushing any pending deltas for the
    /// previous heap first).
    #[inline]
    fn bind_heap(
        &mut self,
        heap_id: u64,
        table: &Arc<DynamicRefTable<R>>,
        measure_counts: bool,
        retire: &mut impl FnMut(Vec<R>),
    ) {
        if self.heap_id != heap_id {
            self.flush_with(measure_counts, retire);
            self.heap_id = heap_id;
            self.table = Some(Arc::clone(table));
        }
    }

    /// Updates `slot` to `resource` (borrowed), skipping `clone()` if this
    /// worker's local buffer already holds a reference for `resource`.
    pub(super) fn keep_ref(
        &mut self,
        heap_id: u64,
        table: &Arc<DynamicRefTable<R>>,
        slot: &AtomicUsize,
        resource: Option<&R>,
        measure_counts: bool,
        retire: &mut impl FnMut(Vec<R>),
    ) {
        let new_raw = resource.map_or(0, KeepResource::as_raw_id);
        if slot.load(Ordering::Acquire) == new_raw {
            if measure_counts {
                crate::cpu_counts::kept_wait(None);
            }
            return;
        }
        self.bind_heap(heap_id, table, measure_counts, retire);
        let inserted_fresh = if let Some(res) = resource {
            let entry = self.entries.entry(new_raw).or_default();
            if entry.res.is_none() {
                entry.res = Some(res.clone());
                entry.delta == 0
            } else {
                false
            }
        } else {
            false
        };
        let old_raw = swap_slot(slot, new_raw);
        if old_raw == new_raw {
            if inserted_fresh {
                // Concurrent writer already installed `new_raw`; discard our
                // unused fresh entry so we don't needlessly retire it.
                if let Some(removed) = self.entries.remove(&new_raw) {
                    drop(removed.res);
                }
            }
            if measure_counts {
                crate::cpu_counts::kept_wait(None);
            }
            return;
        }
        if new_raw != 0 {
            self.entries.get_mut(&new_raw).expect("entry just ensured").delta += 1;
        }
        if old_raw != 0 {
            self.entries.entry(old_raw).or_default().delta -= 1;
        }
        if self.entries.len() >= LOCAL_FLUSH_CAP {
            self.flush_with(measure_counts, retire);
            self.heap_id = heap_id;
            self.table = Some(Arc::clone(table));
        }
    }

    /// Updates `slot` to `resource` (owned), moving it into the local buffer
    /// on first sight instead of cloning.
    pub(super) fn keep_owned(
        &mut self,
        heap_id: u64,
        table: &Arc<DynamicRefTable<R>>,
        slot: &AtomicUsize,
        resource: Option<R>,
        measure_counts: bool,
        retire: &mut impl FnMut(Vec<R>),
    ) {
        let new_raw = resource.as_ref().map_or(0, KeepResource::as_raw_id);
        if slot.load(Ordering::Acquire) == new_raw {
            // Slot already holds this resource; drop caller's extra ref.
            drop(resource);
            return;
        }
        self.bind_heap(heap_id, table, measure_counts, retire);
        let mut extra_drop = None;
        let inserted_fresh = if let Some(res) = resource {
            let entry = self.entries.entry(new_raw).or_default();
            if entry.res.is_none() {
                entry.res = Some(res);
                entry.delta == 0
            } else {
                // Local buffer already holds a live ref; drop caller's extra
                // ref safely (the local ref keeps it alive).
                extra_drop = Some(res);
                false
            }
        } else {
            false
        };
        let old_raw = swap_slot(slot, new_raw);
        drop(extra_drop);
        if old_raw == new_raw {
            if inserted_fresh {
                if let Some(removed) = self.entries.remove(&new_raw) {
                    drop(removed.res);
                }
            }
            return;
        }
        if new_raw != 0 {
            self.entries.get_mut(&new_raw).expect("entry just ensured").delta += 1;
        }
        if old_raw != 0 {
            self.entries.entry(old_raw).or_default().delta -= 1;
        }
        if self.entries.len() >= LOCAL_FLUSH_CAP {
            self.flush_with(measure_counts, retire);
            self.heap_id = heap_id;
            self.table = Some(Arc::clone(table));
        }
    }

    /// Flushes all buffered deltas to the bound [`DynamicRefTable`], drops
    /// redundant local clones while any retiring refs are still alive, and
    /// delivers retiring resources in a single batch to `retire`.
    pub(super) fn flush_with(
        &mut self,
        measure_counts: bool,
        retire: &mut impl FnMut(Vec<R>),
    ) {
        let Some(table) = self.table.take() else {
            self.heap_id = 0;
            self.entries.clear();
            return;
        };
        self.heap_id = 0;
        if self.entries.is_empty() {
            return;
        }
        self.scratch.clear();
        self.scratch.extend(self.entries.drain().map(|(raw, entry)| {
            (shard_index(raw) as u8, raw, entry.delta, entry.res)
        }));
        let mut to_retire = Vec::new();
        self.to_drop.clear();
        table.apply_batch(&mut self.scratch, &mut to_retire, &mut self.to_drop, measure_counts);
        // Drop redundant local clones BEFORE moving `to_retire` out, so any
        // extra clone of a resource in `to_retire` cannot be the final ref.
        self.to_drop.clear();
        // Bound retained TLS scratch allocations after giant load-screen lists.
        if self.entries.capacity() > 512 {
            self.entries.shrink_to(256);
        }
        if self.scratch.capacity() > 512 {
            self.scratch.shrink_to(256);
        }
        if self.to_drop.capacity() > 512 {
            self.to_drop.shrink_to(256);
        }
        if !to_retire.is_empty() {
            retire(to_retire);
        }
    }
}

struct ThreadLocalState {
    depth: u32,
    buf: LocalBuffer<ID3D12Resource>,
}

thread_local! {
    static LOCAL: RefCell<ThreadLocalState> = RefCell::new(ThreadLocalState {
        depth: 0,
        buf: LocalBuffer::new(),
    });
}

/// RAII scope bracketing a list chunk translation on a worker thread.
///
/// While active (and `VICTORY_KEEP_REF_LOCAL=1`), dynamic slot `keep` /
/// `keep_ref` calls buffer deltas per worker and flush once when the outermost
/// scope exits (including on unwind). When `VICTORY_KEEP_REF_LOCAL` is unset,
/// [`KeepRefScope::enter`] is a zero-cost no-op.
pub(crate) struct KeepRefScope {
    active: bool,
}

impl KeepRefScope {
    #[inline]
    pub(crate) fn enter() -> Self {
        if !keep_ref_local_on() {
            return Self { active: false };
        }
        LOCAL.with(|cell| {
            cell.borrow_mut().depth += 1;
        });
        Self { active: true }
    }
}

impl Drop for KeepRefScope {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let measure = crate::cpu_counts::enabled();
        LOCAL.with(|cell| {
            let mut state = cell.borrow_mut();
            state.depth -= 1;
            if state.depth == 0 {
                state.buf.flush_with(measure, &mut crate::host::retire_resources);
            }
        });
    }
}

/// Flushes any pending thread-local deltas on the current thread while keeping
/// the enclosing [`KeepRefScope`] active (used by `list/thin.rs` before
/// signalling `done` or releasing `scheduled` when draining multi-chunk lists).
#[inline]
pub(crate) fn flush_local_scope() {
    if !keep_ref_local_on() {
        return;
    }
    let measure = crate::cpu_counts::enabled();
    LOCAL.with(|cell| {
        cell.borrow_mut().buf.flush_with(measure, &mut crate::host::retire_resources);
    });
}

/// Flushes any pending thread-local deltas for `heap_id` on the current thread
/// (used by `HostHeap::release(..., true)` as a belt-and-suspenders guard).
pub(super) fn flush_current_for(heap_id: u64) {
    let measure = crate::cpu_counts::enabled();
    LOCAL.with(|cell| {
        let mut state = cell.borrow_mut();
        if state.buf.heap_id == heap_id {
            state.buf.flush_with(measure, &mut crate::host::retire_resources);
        }
    });
}

/// Dynamic-slot fast path for `HostHeap::keep_ref_into`.
pub(super) fn keep_dynamic_ref(
    heap_id: u64,
    table: &Arc<DynamicRefTable<ID3D12Resource>>,
    slot: &AtomicUsize,
    resource: Option<&ID3D12Resource>,
    retired: Option<&mut Vec<ID3D12Resource>>,
) {
    let measure = crate::cpu_counts::enabled();
    let new_raw = resource.map_or(0, KeepResource::as_raw_id);
    if slot.load(Ordering::Acquire) == new_raw {
        if measure {
            crate::cpu_counts::kept_wait(None);
        }
        return;
    }
    // If the caller did not supply an explicit retirement sink and a
    // KeepRefScope is active on this thread, buffer in TLS until chunk end.
    if retired.is_none() {
        let buffered = LOCAL.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.depth > 0 {
                state.buf.keep_ref(
                    heap_id,
                    table,
                    slot,
                    resource,
                    measure,
                    &mut crate::host::retire_resources,
                );
                true
            } else {
                false
            }
        });
        if buffered {
            return;
        }
    }
    // Immediate path (outside KeepRefScope, e.g. card_steps or unit tests).
    let old_raw = swap_slot(slot, new_raw);
    if old_raw == new_raw {
        if measure {
            crate::cpu_counts::kept_wait(None);
        }
        return;
    }
    let mut to_retire = Vec::new();
    let mut to_drop = Vec::new();
    if new_raw != 0 {
        table.apply_one(new_raw, 1, resource.cloned(), &mut to_retire, &mut to_drop, measure);
    }
    if old_raw != 0 {
        table.apply_one(old_raw, -1, None, &mut to_retire, &mut to_drop, measure);
    }
    drop(to_drop);
    if !to_retire.is_empty() {
        match retired {
            Some(out) => out.extend(to_retire),
            None if to_retire.len() == 1 => crate::host::retire_resource(to_retire.pop().unwrap()),
            None => crate::host::retire_resources(to_retire),
        }
    }
}

/// Dynamic-slot fast path for `HostHeap::keep`.
pub(super) fn keep_dynamic_owned(
    heap_id: u64,
    table: &Arc<DynamicRefTable<ID3D12Resource>>,
    slot: &AtomicUsize,
    resource: Option<ID3D12Resource>,
) {
    let measure = crate::cpu_counts::enabled();
    let new_raw = resource.as_ref().map_or(0, KeepResource::as_raw_id);
    if slot.load(Ordering::Acquire) == new_raw {
        drop(resource);
        return;
    }
    let mut resource = resource;
    let buffered = LOCAL.with(|cell| {
        let mut state = cell.borrow_mut();
        if state.depth > 0 {
            state.buf.keep_owned(
                heap_id,
                table,
                slot,
                resource.take(),
                measure,
                &mut crate::host::retire_resources,
            );
            true
        } else {
            false
        }
    });
    if buffered {
        return;
    }
    let old_raw = swap_slot(slot, new_raw);
    if old_raw == new_raw {
        drop(resource);
        return;
    }
    let mut to_retire = Vec::new();
    let mut to_drop = Vec::new();
    if new_raw != 0 {
        table.apply_one(new_raw, 1, resource.take(), &mut to_retire, &mut to_drop, measure);
    }
    if old_raw != 0 {
        table.apply_one(old_raw, -1, None, &mut to_retire, &mut to_drop, measure);
    }
    drop(to_drop);
    if !to_retire.is_empty() {
        if to_retire.len() == 1 {
            crate::host::retire_resource(to_retire.pop().unwrap());
        } else {
            crate::host::retire_resources(to_retire);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
    use std::sync::{Barrier, mpsc};

    /// Pure-Rust refcounted test resource tracking clone (`AddRef`) count,
    /// live drop count, and early-free checks against a simulated GPU fence.
    #[repr(align(16))]
    struct FakeInner {
        id: u64,
        clones: Arc<AtomicU64>,
        freed: Arc<AtomicU64>,
        completed_fence: Arc<AtomicU64>,
        min_free_fence: AtomicU64,
        active_slots: AtomicU64,
    }

    impl Drop for FakeInner {
        fn drop(&mut self) {
            assert_eq!(
                self.active_slots.load(Ordering::SeqCst),
                0,
                "resource {} freed while still referenced by a live slot!",
                self.id
            );
            let done = self.completed_fence.load(Ordering::SeqCst);
            let need = self.min_free_fence.load(Ordering::SeqCst);
            assert!(
                done >= need,
                "resource {} freed early: completed fence {done} < required {need}",
                self.id
            );
            self.freed.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct FakeRes(Arc<FakeInner>);

    impl Clone for FakeRes {
        fn clone(&self) -> Self {
            self.0.clones.fetch_add(1, Ordering::Relaxed);
            Self(Arc::clone(&self.0))
        }
    }

    impl FakeRes {
        fn new(
            id: u64,
            clones: &Arc<AtomicU64>,
            freed: &Arc<AtomicU64>,
            completed_fence: &Arc<AtomicU64>,
        ) -> Self {
            Self(Arc::new(FakeInner {
                id,
                clones: Arc::clone(clones),
                freed: Arc::clone(freed),
                completed_fence: Arc::clone(completed_fence),
                min_free_fence: AtomicU64::new(0),
                active_slots: AtomicU64::new(0),
            }))
        }

        fn strong_count(&self) -> usize {
            Arc::strong_count(&self.0)
        }

        fn require_fence(&self, fence: u64) {
            self.0.min_free_fence.fetch_max(fence, Ordering::SeqCst);
        }
    }

    impl KeepResource for FakeRes {
        fn as_raw_id(&self) -> usize {
            Arc::as_ptr(&self.0) as usize
        }

        unsafe fn clone_from_raw(raw: usize) -> Self {
            let ptr = raw as *const FakeInner;
            // SAFETY: caller holds READER_BIT pinning a live FakeRes.
            unsafe { Arc::increment_strong_count(ptr) };
            let arc = unsafe { Arc::from_raw(ptr) };
            arc.clones.fetch_add(1, Ordering::Relaxed);
            FakeRes(arc)
        }
    }

    #[test]
    fn no_early_free_or_leak_under_multi_slot_aliasing() {
        let clones = Arc::new(AtomicU64::new(0));
        let freed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slots: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let mut local = LocalBuffer::new();
        let mut retired_batches: Vec<(u64, Vec<FakeRes>)> = Vec::new();
        let mut current_fence = 10u64;

        let res_a = FakeRes::new(1, &clones, &freed, &completed);
        let res_b = FakeRes::new(2, &clones, &freed, &completed);
        let raw_a = res_a.as_raw_id();
        let raw_b = res_b.as_raw_id();

        // Bind res_a into 8 distinct slots inside one list scope: must clone ONLY ONCE!
        let before_clones = clones.load(Ordering::Relaxed);
        for s in &slots[0..8] {
            local.keep_ref(1, &table, s, Some(&res_a), false, &mut |b| {
                retired_batches.push((current_fence, b));
            });
        }
        assert_eq!(clones.load(Ordering::Relaxed) - before_clones, 1, "dedup within list");
        local.flush_with(false, &mut |b| retired_batches.push((current_fence, b)));
        assert_eq!(table.count_of(raw_a), 8);
        assert_eq!(res_a.strong_count(), 2, "caller + single table ref for all 8 slots");
        assert!(retired_batches.is_empty());

        // Drop caller's handle to res_a; table must keep res_a alive across all 8 slots.
        res_a.require_fence(20);
        drop(res_a);
        assert_eq!(freed.load(Ordering::SeqCst), 0);

        // Overwrite 7 of 8 slots with res_b: res_a must NOT retire yet!
        for s in &slots[0..7] {
            local.keep_ref(1, &table, s, Some(&res_b), false, &mut |b| {
                retired_batches.push((current_fence, b));
            });
        }
        local.flush_with(false, &mut |b| retired_batches.push((current_fence, b)));
        assert_eq!(table.count_of(raw_a), 1);
        assert_eq!(table.count_of(raw_b), 7);
        assert!(retired_batches.is_empty(), "res_a still in slot 7");
        assert_eq!(freed.load(Ordering::SeqCst), 0);

        // Overwrite the 8th slot: now res_a must be retired (NOT dropped yet).
        current_fence = 20;
        local.keep_ref(1, &table, &slots[7], Some(&res_b), false, &mut |b| {
            retired_batches.push((current_fence, b));
        });
        local.flush_with(false, &mut |b| retired_batches.push((current_fence, b)));
        assert_eq!(table.count_of(raw_a), 0);
        assert_eq!(retired_batches.len(), 1);
        assert_eq!(retired_batches[0].1.len(), 1);
        assert_eq!(freed.load(Ordering::SeqCst), 0, "res_a waits in retirement queue");

        // Advance fence to 20 and drop retired batch: res_a drops cleanly.
        completed.store(20, Ordering::SeqCst);
        retired_batches.clear();
        assert_eq!(freed.load(Ordering::SeqCst), 1);

        // Clear remaining 8 slots holding res_b.
        res_b.require_fence(30);
        drop(res_b);
        current_fence = 30;
        for s in &slots[0..8] {
            local.keep_ref(1, &table, s, None, false, &mut |b| {
                retired_batches.push((current_fence, b));
            });
        }
        local.flush_with(false, &mut |b| retired_batches.push((current_fence, b)));
        assert_eq!(table.entry_count(), 0);
        assert_eq!(freed.load(Ordering::SeqCst), 1, "res_b waits until fence 30");

        completed.store(30, Ordering::SeqCst);
        retired_batches.clear();
        assert_eq!(freed.load(Ordering::SeqCst), 2, "no leaks");
    }

    #[test]
    fn same_slot_written_and_displaced_in_same_scope_still_retires_past_fence() {
        let clones = Arc::new(AtomicU64::new(0));
        let freed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slot = AtomicUsize::new(0);
        let mut local = LocalBuffer::new();
        let mut retired_batches: Vec<Vec<FakeRes>> = Vec::new();

        let res_a = FakeRes::new(10, &clones, &freed, &completed);
        let res_b = FakeRes::new(11, &clones, &freed, &completed);
        res_a.require_fence(50);

        // Write res_a then overwrite with res_b inside ONE scope (net delta == 0).
        local.keep_ref(1, &table, &slot, Some(&res_a), false, &mut |b| retired_batches.push(b));
        local.keep_ref(1, &table, &slot, Some(&res_b), false, &mut |b| retired_batches.push(b));
        drop(res_a);
        // Flushing must NOT drop res_a synchronously; it must place res_a in retired_batches!
        local.flush_with(false, &mut |b| retired_batches.push(b));
        assert_eq!(freed.load(Ordering::SeqCst), 0, "res_a must not drop before fence");
        assert_eq!(retired_batches.len(), 1);
        assert_eq!(retired_batches[0].len(), 1);

        completed.store(50, Ordering::SeqCst);
        retired_batches.clear();
        assert_eq!(freed.load(Ordering::SeqCst), 1);

        // Clean up res_b.
        drop(res_b);
        local.keep_ref(1, &table, &slot, None, false, &mut |b| retired_batches.push(b));
        local.flush_with(false, &mut |b| retired_batches.push(b));
        retired_batches.clear();
        assert_eq!(freed.load(Ordering::SeqCst), 2);
        assert_eq!(table.entry_count(), 0);
    }

    #[test]
    fn local_scope_batches_retirements_and_deduplicates_clones() {
        let clones = Arc::new(AtomicU64::new(0));
        let freed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(u64::MAX));
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slots: Vec<AtomicUsize> = (0..128).map(|_| AtomicUsize::new(0)).collect();
        let mut local = LocalBuffer::new();
        let mut send_calls = 0usize;

        let batch_a: Vec<FakeRes> = (0..8)
            .map(|i| FakeRes::new(i, &clones, &freed, &completed))
            .collect();
        let batch_b: Vec<FakeRes> = (8..16)
            .map(|i| FakeRes::new(i, &clones, &freed, &completed))
            .collect();

        // Populate 128 slots with 8 distinct resources (16x reuse each).
        for (idx, s) in slots.iter().enumerate() {
            local.keep_ref(1, &table, s, Some(&batch_a[idx % 8]), false, &mut |_| {
                send_calls += 1;
            });
        }
        local.flush_with(false, &mut |_| send_calls += 1);
        assert_eq!(clones.load(Ordering::Relaxed), 8, "1 clone per distinct resource, not 128");
        assert_eq!(send_calls, 0);

        // Overwrite all 128 slots with batch_b in one list: must retire all 8 of batch_a in ONE send!
        drop(batch_a);
        for (idx, s) in slots.iter().enumerate() {
            local.keep_ref(1, &table, s, Some(&batch_b[idx % 8]), false, &mut |v| {
                send_calls += 1;
                assert_eq!(v.len(), 8);
            });
        }
        local.flush_with(false, &mut |v| {
            send_calls += 1;
            assert_eq!(v.len(), 8);
        });
        assert_eq!(send_calls, 1, "one batched retirement send for 128 displaced slots");
        assert_eq!(clones.load(Ordering::Relaxed), 16, "16 total clones for 256 slot writes");
        assert_eq!(freed.load(Ordering::SeqCst), 8);

        // Clear all slots via release_deltas.
        drop(batch_b);
        let mut deltas = HashMap::with_hasher(BuildHasherDefault::default());
        for s in &slots {
            let old = swap_slot(s, 0);
            if old != 0 {
                *deltas.entry(old).or_insert(0) -= 1;
            }
        }
        let mut retired = Vec::new();
        table.apply_release_deltas(deltas, &mut retired);
        assert_eq!(retired.len(), 8);
        drop(retired);
        assert_eq!(freed.load(Ordering::SeqCst), 16);
        assert_eq!(table.entry_count(), 0);
    }

    #[test]
    fn concurrent_12_workers_no_early_free_no_leak_and_concurrent_readers() {
        const WORKERS: usize = 12;
        const SLOTS_PER_WORKER: usize = 64;
        const TOTAL_SLOTS: usize = WORKERS * SLOTS_PER_WORKER;
        const RESOURCES: usize = 48;

        let clones = Arc::new(AtomicU64::new(0));
        let freed = Arc::new(AtomicU64::new(0));
        let started_fence = Arc::new(AtomicU64::new(1));
        let completed_fence = Arc::new(AtomicU64::new(0));
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slots: Arc<Vec<AtomicUsize>> =
            Arc::new((0..TOTAL_SLOTS).map(|_| AtomicUsize::new(0)).collect());
        let pool: Arc<Vec<FakeRes>> = Arc::new(
            (0..RESOURCES)
                .map(|i| FakeRes::new(i as u64, &clones, &freed, &completed_fence))
                .collect(),
        );
        let total_created = Arc::new(AtomicU64::new(RESOURCES as u64));
        let (tx, rx) = mpsc::channel::<(u64, Vec<FakeRes>)>();
        let stop_readers = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(WORKERS + 2));

        let mut leftover_pending: Vec<(u64, Vec<FakeRes>)> = Vec::new();
        std::thread::scope(|scope| {
            // 12 worker threads each owning disjoint slices of dynamic slots,
            // flushing once per simulated list. Also creates ephemeral resources
            // whose only remaining references live in DynamicRefTable/retirement
            // so Drop actively verifies no early free mid-run.
            for w in 0..WORKERS {
                let table = Arc::clone(&table);
                let slots = Arc::clone(&slots);
                let pool = Arc::clone(&pool);
                let clones = Arc::clone(&clones);
                let freed = Arc::clone(&freed);
                let completed = Arc::clone(&completed_fence);
                let total_created = Arc::clone(&total_created);
                let started = Arc::clone(&started_fence);
                let tx = tx.clone();
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut local = LocalBuffer::new();
                    let mut seed = (w as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut next = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) as usize
                    };
                    let base = w * SLOTS_PER_WORKER;
                    barrier.wait();
                    for list in 0..40u64 {
                        // One fresh ephemeral resource per worker per list, bound to
                        // multiple slots then dropped by the worker immediately.
                        let id = total_created.fetch_add(1, Ordering::SeqCst);
                        let eph = FakeRes::new(id, &clones, &freed, &completed);
                        for k in 0..SLOTS_PER_WORKER {
                            let use_eph = k < 4 && (list & 1 == 0);
                            let res = if use_eph {
                                Some(&eph)
                            } else {
                                pool.get(next() % (RESOURCES + 4))
                            };
                            if (next() & 3) == 0 {
                                local.keep_owned(
                                    1,
                                    &table,
                                    &slots[base + k],
                                    res.cloned(),
                                    false,
                                    &mut |batch| {
                                        let f = started.fetch_add(1, Ordering::SeqCst);
                                        for r in &batch {
                                            r.require_fence(f);
                                        }
                                        tx.send((f, batch)).unwrap();
                                    },
                                );
                            } else {
                                local.keep_ref(
                                    1,
                                    &table,
                                    &slots[base + k],
                                    res,
                                    false,
                                    &mut |batch| {
                                        let f = started.fetch_add(1, Ordering::SeqCst);
                                        for r in &batch {
                                            r.require_fence(f);
                                        }
                                        tx.send((f, batch)).unwrap();
                                    },
                                );
                            }
                        }
                        // Drop ephemeral handle BEFORE flush: local buffer must keep it alive!
                        drop(eph);
                        local.flush_with(false, &mut |batch| {
                            let f = started.fetch_add(1, Ordering::SeqCst);
                            for r in &batch {
                                r.require_fence(f);
                            }
                            tx.send((f, batch)).unwrap();
                        });
                    }
                });
            }

            // Concurrent reader thread simulating both `slots_showing_checked`
            // (lock-free load_raw) and `kept_in` (bit-0 clone_slot).
            {
                let slots = Arc::clone(&slots);
                let stop = Arc::clone(&stop_readers);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    let mut observed = 0usize;
                    while !stop.load(Ordering::Acquire) {
                        for (i, s) in slots.iter().enumerate() {
                            if i & 7 == 0 {
                                if let Some(cloned) = clone_slot::<FakeRes>(s) {
                                    observed += (cloned.0.id as usize) & 1;
                                    drop(cloned);
                                }
                            } else if load_raw(s) != 0 {
                                observed += 1;
                            }
                        }
                    }
                    assert!(observed > 0);
                });
            }

            // Collector thread advancing fences and dropping eligible batches.
            barrier.wait();
            for _ in 0..120 {
                while let Ok(item) = rx.try_recv() {
                    leftover_pending.push(item);
                }
                let f = started_fence.load(Ordering::SeqCst).saturating_sub(2);
                completed_fence.store(f, Ordering::SeqCst);
                leftover_pending.retain(|(at, _)| *at > f);
                std::thread::yield_now();
            }
            stop_readers.store(true, Ordering::Release);
        });

        // Drain channel, clear all slots, drop pool, advance fence to MAX -> 0 leaks!
        drop(tx);
        let mut drained = leftover_pending;
        while let Ok(item) = rx.recv() {
            drained.push(item);
        }
        let mut deltas = HashMap::with_hasher(BuildHasherDefault::default());
        for s in slots.iter() {
            let old = swap_slot(s, 0);
            if old != 0 {
                *deltas.entry(old).or_insert(0) -= 1;
            }
        }
        let mut final_retired = Vec::new();
        table.apply_release_deltas(deltas, &mut final_retired);
        assert_eq!(table.entry_count(), 0, "all table entries removed after clearing slots");
        completed_fence.store(u64::MAX, Ordering::SeqCst);
        drop(drained);
        drop(final_retired);
        drop(pool);
        assert_eq!(
            freed.load(Ordering::SeqCst),
            total_created.load(Ordering::SeqCst),
            "every resource freed (including ephemerals), zero leaks"
        );
    }

    #[test]
    fn concurrent_same_slot_race_signed_delta_sound() {
        // Deliberately race 4 threads on the EXACT SAME 8 slots with delayed
        // flushes to exercise negative intermediate counts in DynamicRefTable.
        let clones = Arc::new(AtomicU64::new(0));
        let freed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(u64::MAX));
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slots: Arc<Vec<AtomicUsize>> =
            Arc::new((0..8).map(|_| AtomicUsize::new(0)).collect());
        let pool: Arc<Vec<FakeRes>> = Arc::new(
            (0..6)
                .map(|i| FakeRes::new(i as u64, &clones, &freed, &completed))
                .collect(),
        );
        let barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|scope| {
            for t in 0..4usize {
                let table = Arc::clone(&table);
                let slots = Arc::clone(&slots);
                let pool = Arc::clone(&pool);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut local = LocalBuffer::new();
                    let mut seed = (t as u64 + 17).wrapping_mul(0x517CC1B727220A95);
                    let mut next = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) as usize
                    };
                    barrier.wait();
                    for _ in 0..200 {
                        for _ in 0..16 {
                            let s = &slots[next() % 8];
                            let res = pool.get(next() % 8);
                            local.keep_ref(1, &table, s, res, false, &mut drop);
                        }
                        local.flush_with(false, &mut drop);
                    }
                });
            }
        });

        let mut deltas = HashMap::with_hasher(BuildHasherDefault::default());
        for s in slots.iter() {
            let old = swap_slot(s, 0);
            if old != 0 {
                *deltas.entry(old).or_insert(0) -= 1;
            }
        }
        let mut final_retired = Vec::new();
        table.apply_release_deltas(deltas, &mut final_retired);
        assert_eq!(table.entry_count(), 0);
        drop(final_retired);
        drop(pool);
        assert_eq!(freed.load(Ordering::SeqCst), 6, "zero leaks even under same-slot races");
    }

    /// 12-worker contention timing test matching the HEAVY frame workload:
    /// 393,216-slot dynamic ring, ~50,000 dynamic slot writes/frame across 204
    /// lists/frame, 1,500 distinct resources with realistic hot/cold skew, and
    /// concurrent retirement channel publishing.
    ///
    /// Run via build lane:
    /// `cargo test -p victory-gpu --release --lib keep_ref_local_contention_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn keep_ref_local_contention_timing() {
        const WORKERS: usize = 12;
        const RING_SLOTS: usize = 393_216;
        const FRAMES: usize = 40;
        const LISTS_PER_WORKER_PER_FRAME: usize = 17; // 12 * 17 = 204 lists/frame
        const SLOTS_PER_LIST: usize = 245; // 204 * 245 = 49,980 slots/frame
        const TABLES_PER_LIST: usize = 41; // ~6 slots/table, matching 8,350 tables/frame
        const RESOURCES: usize = 1_500;

        let completed = Arc::new(AtomicU64::new(u64::MAX));
        let clones_base = Arc::new(AtomicU64::new(0));
        let freed_base = Arc::new(AtomicU64::new(0));
        let pool_base: Arc<Vec<FakeRes>> = Arc::new(
            (0..RESOURCES)
                .map(|i| FakeRes::new(i as u64, &clones_base, &freed_base, &completed))
                .collect(),
        );

        // Precompute realistic resource selection: 40% hot (32 constant/common buffers),
        // 40% warm (256 scene buffers/textures), 20% cold (all 1,500).
        let pick_res = |r: usize| -> usize {
            match r % 10 {
                0..=3 => (r / 10) % 32,
                4..=7 => 32 + ((r / 10) % 256),
                _ => (r / 10) % RESOURCES,
            }
        };

        // --- Baseline: per-slot Mutex<Option<FakeRes>> + dynamic_identity + per-slot mpsc::send ---
        let kept_base: Arc<Vec<Mutex<Option<FakeRes>>>> =
            Arc::new((0..RING_SLOTS).map(|_| Mutex::new(None)).collect());
        let identity_base: Arc<Vec<AtomicUsize>> =
            Arc::new((0..RING_SLOTS).map(|_| AtomicUsize::new(0)).collect());
        let cursor_base = Arc::new(AtomicUsize::new(0));
        let (tx_base, rx_base) = mpsc::channel::<(u64, FakeRes)>();
        let sends_base = Arc::new(AtomicU64::new(0));
        let locks_base = Arc::new(AtomicU64::new(0));
        let skips_base = Arc::new(AtomicU64::new(0));
        let barrier = Arc::new(Barrier::new(WORKERS));

        let t0 = std::time::Instant::now();
        let sum_ns_base = Arc::new(AtomicU64::new(0));
        std::thread::scope(|scope| {
            for w in 0..WORKERS {
                let kept = Arc::clone(&kept_base);
                let id = Arc::clone(&identity_base);
                let cursor = Arc::clone(&cursor_base);
                let pool = Arc::clone(&pool_base);
                let tx = tx_base.clone();
                let sends = Arc::clone(&sends_base);
                let locks = Arc::clone(&locks_base);
                let skips = Arc::clone(&skips_base);
                let sum_ns = Arc::clone(&sum_ns_base);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut seed = (w as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut next = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) as usize
                    };
                    barrier.wait();
                    let wt0 = std::time::Instant::now();
                    for frame in 0..FRAMES {
                        for _ in 0..LISTS_PER_WORKER_PER_FRAME {
                            let per_table = SLOTS_PER_LIST / TABLES_PER_LIST;
                            for _ in 0..TABLES_PER_LIST {
                                let start = cursor.fetch_add(per_table, Ordering::Relaxed) % RING_SLOTS;
                                for k in 0..per_table {
                                    let idx = (start + k) % RING_SLOTS;
                                    let res = &pool[pick_res(next())];
                                    let raw = res.as_raw_id();
                                    if id[idx].load(Ordering::Acquire) == raw {
                                        skips.fetch_add(1, Ordering::Relaxed);
                                        continue;
                                    }
                                    locks.fetch_add(1, Ordering::Relaxed);
                                    let old = {
                                        let mut guard = kept[idx].lock().unwrap();
                                        if guard.as_ref().map(KeepResource::as_raw_id) == Some(raw) {
                                            None
                                        } else {
                                            let old = std::mem::replace(&mut *guard, Some(res.clone()));
                                            id[idx].store(raw, Ordering::Release);
                                            old
                                        }
                                    };
                                    if let Some(old) = old {
                                        sends.fetch_add(1, Ordering::Relaxed);
                                        tx.send((frame as u64, old)).unwrap();
                                    }
                                }
                            }
                        }
                    }
                    sum_ns.fetch_add(wt0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                });
            }
        });
        let wall_base = t0.elapsed();
        drop(tx_base);
        let relay_t0 = std::time::Instant::now();
        let mut base_recv = 0usize;
        while let Ok((_, r)) = rx_base.recv() {
            drop(r);
            base_recv += 1;
        }
        let relay_base = relay_t0.elapsed();

        // --- New: VICTORY_KEEP_REF_LOCAL (AtomicUsize + KeepRefLocal + 64-shard DynamicRefTable + batched mpsc) ---
        let clones_new = Arc::new(AtomicU64::new(0));
        let freed_new = Arc::new(AtomicU64::new(0));
        let pool_new: Arc<Vec<FakeRes>> = Arc::new(
            (0..RESOURCES)
                .map(|i| FakeRes::new(i as u64, &clones_new, &freed_new, &completed))
                .collect(),
        );
        let table = Arc::new(DynamicRefTable::<FakeRes>::new());
        let slots_new: Arc<Vec<AtomicUsize>> =
            Arc::new((0..RING_SLOTS).map(|_| AtomicUsize::new(0)).collect());
        let cursor_new = Arc::new(AtomicUsize::new(0));
        let (tx_new, rx_new) = mpsc::channel::<(u64, Vec<FakeRes>)>();
        let sends_new = Arc::new(AtomicU64::new(0));
        let retired_items_new = Arc::new(AtomicU64::new(0));
        let sum_ns_new = Arc::new(AtomicU64::new(0));

        let t1 = std::time::Instant::now();
        std::thread::scope(|scope| {
            for w in 0..WORKERS {
                let table = Arc::clone(&table);
                let slots = Arc::clone(&slots_new);
                let cursor = Arc::clone(&cursor_new);
                let pool = Arc::clone(&pool_new);
                let tx = tx_new.clone();
                let sends = Arc::clone(&sends_new);
                let retired_items = Arc::clone(&retired_items_new);
                let sum_ns = Arc::clone(&sum_ns_new);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let mut local = LocalBuffer::new();
                    let mut seed = (w as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut next = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) as usize
                    };
                    barrier.wait();
                    let wt0 = std::time::Instant::now();
                    for frame in 0..FRAMES {
                        for _ in 0..LISTS_PER_WORKER_PER_FRAME {
                            let per_table = SLOTS_PER_LIST / TABLES_PER_LIST;
                            for _ in 0..TABLES_PER_LIST {
                                let start = cursor.fetch_add(per_table, Ordering::Relaxed) % RING_SLOTS;
                                for k in 0..per_table {
                                    let idx = (start + k) % RING_SLOTS;
                                    let res = &pool[pick_res(next())];
                                    local.keep_ref(1, &table, &slots[idx], Some(res), false, &mut |batch| {
                                        sends.fetch_add(1, Ordering::Relaxed);
                                        retired_items.fetch_add(batch.len() as u64, Ordering::Relaxed);
                                        tx.send((frame as u64, batch)).unwrap();
                                    });
                                }
                            }
                            local.flush_with(false, &mut |batch| {
                                sends.fetch_add(1, Ordering::Relaxed);
                                retired_items.fetch_add(batch.len() as u64, Ordering::Relaxed);
                                tx.send((frame as u64, batch)).unwrap();
                            });
                        }
                    }
                    sum_ns.fetch_add(wt0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                });
            }
        });
        let wall_new = t1.elapsed();
        drop(tx_new);
        let relay_t1 = std::time::Instant::now();
        let mut new_recv = 0usize;
        while let Ok((_, batch)) = rx_new.recv() {
            new_recv += batch.len();
            drop(batch);
        }
        let relay_new = relay_t1.elapsed();

        let f = FRAMES as f64;
        let base_sum_ms_f = sum_ns_base.load(Ordering::Relaxed) as f64 / 1e6 / f;
        let new_sum_ms_f = sum_ns_new.load(Ordering::Relaxed) as f64 / 1e6 / f;
        let base_wall_ms_f = wall_base.as_secs_f64() * 1e3 / f;
        let new_wall_ms_f = wall_new.as_secs_f64() * 1e3 / f;
        let base_relay_ms_f = relay_base.as_secs_f64() * 1e3 / f;
        let new_relay_ms_f = relay_new.as_secs_f64() * 1e3 / f;

        println!(
            "=== keep_ref_local 12-worker contention timing ({FRAMES} frames, ~50k slots/f) ==="
        );
        println!(
            "BASELINE: sum_workers={base_sum_ms_f:.2} ms/f, wall={base_wall_ms_f:.2} ms/f, relay_drain={base_relay_ms_f:.2} ms/f | locks={:.0}/f, skips={:.0}/f, clones={:.0}/f, mpsc_sends={:.0}/f (recv={base_recv})",
            locks_base.load(Ordering::Relaxed) as f64 / f,
            skips_base.load(Ordering::Relaxed) as f64 / f,
            clones_base.load(Ordering::Relaxed) as f64 / f,
            sends_base.load(Ordering::Relaxed) as f64 / f,
        );
        println!(
            "LOCAL   : sum_workers={new_sum_ms_f:.2} ms/f, wall={new_wall_ms_f:.2} ms/f, relay_drain={new_relay_ms_f:.2} ms/f | clones={:.0}/f, mpsc_sends={:.1}/f, retired_res={:.1}/f (recv={new_recv})",
            clones_new.load(Ordering::Relaxed) as f64 / f,
            sends_new.load(Ordering::Relaxed) as f64 / f,
            retired_items_new.load(Ordering::Relaxed) as f64 / f,
        );
        println!(
            "SPEEDUP : sum_workers={:.2}x (saved {:.2} ms/f), wall={:.2}x, relay_drain={:.2}x",
            base_sum_ms_f / new_sum_ms_f.max(1e-6),
            base_sum_ms_f - new_sum_ms_f,
            base_wall_ms_f / new_wall_ms_f.max(1e-6),
            base_relay_ms_f / new_relay_ms_f.max(1e-6),
        );
        assert!(new_sum_ms_f < base_sum_ms_f, "local path must beat baseline under 12-worker contention");
    }
}
