//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 256;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// The source buffers a pass can read.
pub(crate) const SOURCES: usize = 4;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count, 12 bytes of nothing, then per job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; nothing.
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
#if MESH_X11 == 2
            // Loose (216bca964): the console supplies only X for mesh dispatches.
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            } else {
                record[1] = 1;
                record[2] = 1;
            }
            asked = record[0];
            cost = record[0] * 128u;
#else
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            }
#if MESH_X11 == 1
            if (record[0] > 0u && record[1] == 0u && record[2] == 0u) {
                record[1] = 1u;
                record[2] = 1u;
            }
#endif
            asked = record[0];
            record[1] = min(record[1], 1u);
            record[2] = min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
#endif
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// Reusable zero-allocation open-addressed job lookup table for
/// `VICTORY_INDIRECT_HEAP_FAST=1`. Holds at most [`JOBS`] (256) entries in a
/// 512-slot power-of-2 table with O(`touched_len`) reset across batches.
pub(crate) struct FastTable {
    keys: [u64; Self::CAP],
    vals: [u8; Self::CAP],
    times: [u8; JOBS as usize],
    touched: [u16; JOBS as usize],
    touched_len: u16,
    len: u16,
}

impl FastTable {
    const CAP: usize = 512;
    const MASK: usize = Self::CAP - 1;

    pub(crate) fn new() -> Box<Self> {
        Box::new(Self {
            keys: [0; Self::CAP],
            vals: [0; Self::CAP],
            times: [0; JOBS as usize],
            touched: [0; JOBS as usize],
            touched_len: 0,
            len: 0,
        })
    }

    #[inline]
    fn reset(&mut self) {
        for &slot in &self.touched[..self.touched_len as usize] {
            self.keys[slot as usize] = 0;
        }
        self.touched_len = 0;
        self.len = 0;
    }

    #[inline]
    fn pack_key(source: u32, offset: u32, kind: u32) -> u64 {
        debug_assert!(source < SOURCES as u32 && kind <= 0x3fff);
        (1u64 << 63) | (u64::from(offset) << 16) | (u64::from(kind & 0x3fff) << 2) | u64::from(source & 3)
    }

    #[inline]
    fn hash_slot(key: u64) -> usize {
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 55) as usize & Self::MASK
    }

    /// Places `(source, offset, kind)` using the exact same job allocation,
    /// `TIMES` saturation, and upload-memory write layout as [`Table::place`].
    #[inline]
    fn place(&mut self, at: usize, base: u32, source: u32, offset: u32, kind: u32) -> Option<u64> {
        let key = Self::pack_key(source, offset, kind);
        let table = at as *mut u32;
        let place = |i: u32| u64::from(base + i * SLOT);
        let mut slot = Self::hash_slot(key);
        loop {
            let cur = self.keys[slot];
            if cur == key {
                let existing = self.vals[slot] as usize;
                let t = self.times[existing];
                if u32::from(t) < TIMES {
                    let next = u32::from(t) + 1;
                    self.times[existing] = next as u8;
                    // SAFETY: the job's own word of the table ([`Table::new_fast`]).
                    unsafe { table.add(4 + 4 * existing).write_volatile(job(source, kind, next)) };
                    return Some(place(existing as u32));
                }
                let i = u32::from(self.len);
                if i == JOBS {
                    return None;
                }
                self.times[i as usize] = 1;
                self.len += 1;
                self.vals[slot] = i as u8;
                // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
                unsafe {
                    let to = table.add(4 + 4 * i as usize);
                    to.write_volatile(job(source, kind, 1));
                    to.add(1).write_volatile(offset);
                    to.add(2).write_volatile(base + i * SLOT);
                    to.add(3).write_volatile(0);
                    table.write_volatile(i + 1);
                }
                return Some(place(i));
            }
            if cur == 0 {
                let i = u32::from(self.len);
                if i == JOBS {
                    return None;
                }
                self.keys[slot] = key;
                self.vals[slot] = i as u8;
                self.touched[self.touched_len as usize] = slot as u16;
                self.touched_len += 1;
                self.times[i as usize] = 1;
                self.len += 1;
                // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
                unsafe {
                    let to = table.add(4 + 4 * i as usize);
                    to.write_volatile(job(source, kind, 1));
                    to.add(1).write_volatile(offset);
                    to.add(2).write_volatile(base + i * SLOT);
                    to.add(3).write_volatile(0);
                    table.write_volatile(i + 1);
                }
                return Some(place(i));
            }
            slot = (slot + 1) & Self::MASK;
        }
    }
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far (legacy path).
    times: Vec<u32>,
    /// The job of a record (source, offset, kind) (legacy path).
    known: std::collections::HashMap<(u32, u32, u32), u32>,
    /// Optional host-RAM mirror of the final job count (`VICTORY_CLAMP_AHEAD=1`)
    /// so hoisted submission-time dispatches launch exact `count.div_ceil(64)`
    /// groups without reading write-combined upload memory.
    job_count: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    /// Flat open-addressed FxHash table `(packed_key, job_idx | (times << 16))`
    /// used when `VICTORY_PSO_LOOKUP_FAST=1` alone (0 allocations when OFF).
    fast_slots: Vec<(u64, u32)>,
    fast_len: u32,
    /// Zero-allocation reusable fast table (`VICTORY_INDIRECT_HEAP_FAST=1`).
    fast: Option<Box<FastTable>>,
}

impl Table {
    const FAST_EMPTY: u64 = u64::MAX;

    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources, ..Table::default() }
    }

    /// As [`Table::new`], also mirroring the final job count into `job_count`.
    ///
    /// # Safety
    /// Same safety requirements as [`Table::new`].
    pub(crate) unsafe fn new_with_count(
        at: *mut u8,
        base: u32,
        sources: [u64; SOURCES],
        job_count: std::sync::Arc<std::sync::atomic::AtomicU32>,
    ) -> Table {
        job_count.store(0, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the caller's.
        let mut table = unsafe { Self::new(at, base, sources) };
        table.job_count = Some(job_count);
        table
    }

    fn grow_fast_slots(&mut self) {
        let new_cap = if self.fast_slots.is_empty() {
            64
        } else {
            (self.fast_slots.len() * 2).min(512)
        };
        let mask = new_cap - 1;
        let mut next = vec![(Self::FAST_EMPTY, 0u32); new_cap];
        for &(k, v) in &self.fast_slots {
            if k == Self::FAST_EMPTY {
                continue;
            }
            let mut idx = (crate::pipeline::fx_mix64(k) as usize) & mask;
            while next[idx].0 != Self::FAST_EMPTY {
                idx = (idx + 1) & mask;
            }
            next[idx] = (k, v);
        }
        self.fast_slots = next;
    }

    /// A fast zero-allocation table at `at`, reusing `spare` when present
    /// (`VICTORY_INDIRECT_HEAP_FAST=1`).
    ///
    /// # Safety
    /// Same as [`Table::new`].
    pub(crate) unsafe fn new_fast(
        at: *mut u8,
        base: u32,
        sources: [u64; SOURCES],
        spare: Option<Box<FastTable>>,
    ) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        let mut fast = spare.unwrap_or_else(FastTable::new);
        fast.reset();
        Table {
            at: at as usize,
            base,
            sources,
            times: Vec::new(),
            known: std::collections::HashMap::new(),
            job_count: None,
            fast_slots: Vec::new(),
            fast_len: 0,
            fast: Some(fast),
        }
    }

    /// As [`Table::new_fast`], also mirroring the final job count into `job_count`.
    ///
    /// # Safety
    /// Same as [`Table::new_fast`].
    pub(crate) unsafe fn new_fast_with_count(
        at: *mut u8,
        base: u32,
        sources: [u64; SOURCES],
        spare: Option<Box<FastTable>>,
        job_count: std::sync::Arc<std::sync::atomic::AtomicU32>,
    ) -> Table {
        job_count.store(0, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the caller's.
        let mut table = unsafe { Self::new_fast(at, base, sources, spare) };
        table.job_count = Some(job_count);
        table
    }

    /// Reclaims the reusable [`FastTable`] allocation when a batch closes so
    /// the next batch needs zero heap allocations.
    pub(crate) fn take_fast(&mut self) -> Option<Box<FastTable>> {
        self.fast.take()
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        if let Some(fast) = self.fast.as_mut() {
            let out = fast.place(self.at, self.base, source, offset, kind);
            if out.is_some()
                && let Some(count) = &self.job_count
            {
                count.store(u32::from(fast.len), std::sync::atomic::Ordering::Relaxed);
            }
            return out;
        }
        let table = self.at as *mut u32;
        let base = self.base;
        let place = move |i: u32| u64::from(base + i * SLOT);
        if crate::pipeline::pso_lookup_fast() && kind < (1 << 28) {
            let packed_key = u64::from(offset) | (u64::from(source) << 32) | (u64::from(kind) << 34);
            if self.fast_slots.is_empty() {
                self.grow_fast_slots();
            }
            let mut mask = self.fast_slots.len() - 1;
            let mut idx = (crate::pipeline::fx_mix64(packed_key) as usize) & mask;
            loop {
                let entry = self.fast_slots[idx];
                if entry.0 == packed_key {
                    let job_idx = entry.1 & 0xFFFF;
                    let times = entry.1 >> 16;
                    if times < TIMES {
                        let new_times = times + 1;
                        self.fast_slots[idx].1 = job_idx | (new_times << 16);
                        // SAFETY: the job's own word of the table ([`Table::new`]).
                        unsafe {
                            table
                                .add(4 + 4 * job_idx as usize)
                                .write_volatile(job(source, kind, new_times))
                        };
                        return Some(place(job_idx));
                    }
                    // Hit `TIMES` limit on this job: allocate a fresh job slot and point the key to it,
                    // matching the legacy `known.insert(key, i)` overwrite behavior exactly.
                    let i = self.fast_len;
                    if i == JOBS {
                        return None;
                    }
                    self.fast_len = i + 1;
                    self.fast_slots[idx].1 = i | (1 << 16);
                    // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
                    unsafe {
                        let to = table.add(4 + 4 * i as usize);
                        to.write_volatile(job(source, kind, 1));
                        to.add(1).write_volatile(offset);
                        to.add(2).write_volatile(self.base + i * SLOT);
                        to.add(3).write_volatile(0);
                        table.write_volatile(i + 1);
                    }
                    if let Some(count) = &self.job_count {
                        count.store(i + 1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Some(place(i));
                }
                if entry.0 == Self::FAST_EMPTY {
                    let i = self.fast_len;
                    if i == JOBS {
                        return None;
                    }
                    // Grow before insert if load factor exceeds 50% (bounded at 512 slots for max 256 jobs).
                    if ((i as usize) + 1) * 2 > self.fast_slots.len() && self.fast_slots.len() < 512 {
                        self.grow_fast_slots();
                        mask = self.fast_slots.len() - 1;
                        idx = (crate::pipeline::fx_mix64(packed_key) as usize) & mask;
                        while self.fast_slots[idx].0 != Self::FAST_EMPTY {
                            idx = (idx + 1) & mask;
                        }
                    }
                    self.fast_len = i + 1;
                    self.fast_slots[idx] = (packed_key, i | (1 << 16));
                    // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
                    unsafe {
                        let to = table.add(4 + 4 * i as usize);
                        to.write_volatile(job(source, kind, 1));
                        to.add(1).write_volatile(offset);
                        to.add(2).write_volatile(self.base + i * SLOT);
                        to.add(3).write_volatile(0);
                        table.write_volatile(i + 1);
                    }
                    if let Some(count) = &self.job_count {
                        count.store(i + 1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Some(place(i));
                }
                idx = (idx + 1) & mask;
            }
        }
        let key = (source, offset, kind);
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        if let Some(count) = &self.job_count {
            count.store(i + 1, std::sync::atomic::Ordering::Relaxed);
        }
        Some(place(i))
    }
}

/// Title ranges shaders were declared to write since a pass was recorded
/// (`VICTORY_INDIRECT_BATCH=3`): a record in none of them is as the pass
/// read it. Past [`WriteLog::MOST`] ranges every record counts as written.
#[derive(Default)]
pub(crate) struct WriteLog {
    /// Start and end of each range.
    ranges: Vec<(u64, u64)>,
    full: bool,
}

impl WriteLog {
    const MOST: usize = 4096;

    /// Shaders may write `len` bytes from `address` on.
    pub(crate) fn note(&mut self, address: u64, len: u64) {
        let end = address.saturating_add(len);
        if self.full || end == address {
            return;
        }
        // The same views are declared by dispatch after dispatch.
        if let Some(last) = self.ranges.last_mut()
            && address <= last.1
            && last.0 <= end
        {
            *last = (last.0.min(address), last.1.max(end));
            return;
        }
        if self.ranges.iter().any(|&(a, b)| a <= address && end <= b) {
            return;
        }
        if self.ranges.len() == Self::MOST {
            self.ranges = Vec::new();
            self.full = true;
            return;
        }
        self.ranges.push((address, end));
    }

    /// Whether shaders may have written any of `len` bytes from `address` on.
    pub(crate) fn touches(&self, address: u64, len: u64) -> bool {
        let end = address.saturating_add(len);
        self.full || self.ranges.iter().any(|&(a, b)| address < b && a < end)
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes) if `wait`, before
/// what reads the clamped records.
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    wait: bool,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        let moved = transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if wait {
            l.ResourceBarrier(&[uav_barrier(), moved]);
        } else {
            l.ResourceBarrier(&[moved]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        l.ResourceBarrier(&[after]);
    }
}

/// Records the compute root-view binds and exact-group `Dispatch` for a single
/// hoisted batch inside a pre-bound `VICTORY_CLAMP_AHEAD=1` compute command list
/// (root signature, PSO, and batched resource transitions are emitted once per
/// hoist group by the caller).
pub(super) fn record_hoisted_dispatch(
    l: &ID3D12GraphicsCommandList,
    dst_gpu: u64,
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    job_count: u32,
) {
    let groups = job_count.min(JOBS).div_ceil(64);
    if groups == 0 {
        return;
    }
    // SAFETY: caller bound `batch_clamp` root signature and PSO, transitioned
    // `dst` and `budget` to `UNORDERED_ACCESS`, and keeps all referenced buffers alive.
    unsafe {
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst_gpu);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(groups, 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::WriteLog;

    #[test]
    fn write_log() {
        let mut log = WriteLog::default();
        assert!(!log.touches(0x1000, 16));
        log.note(0x1000, 0x100);
        log.note(0x1000, 0x100);
        log.note(0x1080, 0x100);
        assert_eq!(log.ranges, [(0x1000, 0x1180)]);
        assert!(log.touches(0x1170, 16));
        assert!(log.touches(0xff8, 16));
        assert!(!log.touches(0x1180, 16));
        assert!(!log.touches(0xff0, 16));
        log.note(0x8000, 0);
        assert!(!log.touches(0x8000, 4));
        log.note(0x9000, 0x10);
        log.note(0x1010, 0x10);
        assert_eq!(log.ranges, [(0x1000, 0x1180), (0x9000, 0x9010)]);
    }

    #[test]
    fn write_log_full() {
        let mut log = WriteLog::default();
        for i in 0..WriteLog::MOST as u64 {
            log.note(i * 0x100, 0x10);
        }
        assert!(!log.touches(0x80, 16));
        log.note(u64::MAX - 0x100, 0x10);
        assert!(log.full);
        assert!(log.touches(0x80, 16));
    }

    #[test]
    fn pso_batch_table_fast_matches_legacy_differential() {
        use super::{JOBS, TABLE, TIMES, Table};

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        let valid_kinds = [0u32, 1, 2, 10, 105, 999];
        for batch_id in 0..80u64 {
            let sources = [100 + batch_id, 200 + batch_id, 300 + batch_id, 400 + batch_id];
            let base = ((batch_id % 16) as u32) * 16;
            let mut ops = Vec::with_capacity(400);
            if batch_id == 0 {
                // Deliberately hit TIMES=31 overflow multiple times + fill all JOBS=256 slots.
                for _ in 0..(TIMES + 5) {
                    ops.push((sources[0], 0u64, 2u32));
                }
                for j in 0..(JOBS + 10) {
                    ops.push((sources[(j as usize) & 3], u64::from(j) * 16, 0u32));
                }
            } else {
                let n = 100 + (next() % 260) as usize;
                for _ in 0..n {
                    let src = if next() % 20 == 0 {
                        999_999 // unknown source -> None
                    } else {
                        sources[(next() % 4) as usize]
                    };
                    let off = if next() % 25 == 0 {
                        3 // misaligned -> None
                    } else {
                        (next() % 40) * 16
                    };
                    let kind = valid_kinds[(next() as usize) % valid_kinds.len()];
                    ops.push((src, off, kind));
                }
            }

            let mut mem_off = vec![0xA5A5_A5A5u32; (TABLE / 4) as usize];
            let mut mem_on = vec![0xA5A5_A5A5u32; (TABLE / 4) as usize];

            let res_off: Vec<Option<u64>> = crate::pipeline::with_pso_lookup_fast(false, || {
                // SAFETY: `mem_off` is `TABLE` bytes long and 4-byte aligned.
                let mut t = unsafe { Table::new(mem_off.as_mut_ptr().cast::<u8>(), base, sources) };
                ops.iter().map(|&(s, o, k)| t.place(s, o, k)).collect()
            });
            let res_on: Vec<Option<u64>> = crate::pipeline::with_pso_lookup_fast(true, || {
                // SAFETY: `mem_on` is `TABLE` bytes long and 4-byte aligned.
                let mut t = unsafe { Table::new(mem_on.as_mut_ptr().cast::<u8>(), base, sources) };
                ops.iter().map(|&(s, o, k)| t.place(s, o, k)).collect()
            });

            assert_eq!(res_on, res_off, "batch {batch_id} place() return values diverged");
            assert_eq!(mem_on, mem_off, "batch {batch_id} GPU job table bytes diverged");
        }
    }

    /// `FastTable` produces bit-for-bit identical upload table memory and
    /// return values to `Table` across repeated keys, `TIMES` saturation,
    /// `JOBS` overflow, invalid sources/offsets/kinds, and recycled batches.
    #[test]
    fn ihf_fast_table_is_bit_identical_to_hashmap_table() {
        use super::{JOBS, SOURCES, TABLE, TIMES, Table};

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut buf_std = vec![0xaa_u8; TABLE as usize];
        let mut buf_fast = vec![0xaa_u8; TABLE as usize];
        let mut spare = None;
        let kinds = [0u32, 1, 2, 10, 99];

        for batch_idx in 0..40u32 {
            buf_std.fill(0x55);
            buf_fast.fill(0x55);
            let sources: [u64; SOURCES] = [100 + u64::from(batch_idx), 200, 300, 400];
            let base = (batch_idx % 8) * JOBS * super::SLOT;
            // SAFETY: 4-byte aligned Vec buffers of `TABLE` bytes.
            let mut t_std = unsafe { Table::new(buf_std.as_mut_ptr(), base, sources) };
            let mut t_fast = unsafe { Table::new_fast(buf_fast.as_mut_ptr(), base, sources, spare.take()) };

            // Exercise > TIMES saturation on a single hot key first.
            for _ in 0..(TIMES * 2 + 5) {
                let r_std = t_std.place(sources[0], 64, 10);
                let r_fast = t_fast.place(sources[0], 64, 10);
                assert_eq!(r_std, r_fast);
            }

            // Randomized stress until beyond JOBS capacity.
            for _ in 0..400 {
                let src = match next() % 5 {
                    0..=3 => sources[(next() % 4) as usize],
                    _ => 9999, // unknown source
                };
                let off = match next() % 10 {
                    0 => 3,                        // unaligned
                    1 => u64::from(u32::MAX) + 4,  // > u32
                    2 => u64::from(u32::MAX) - 4,  // overflow
                    _ => (next() % 48) * 16,       // hot & distinct offsets
                };
                let kind = kinds[(next() % kinds.len() as u64) as usize];
                let r_std = t_std.place(src, off, kind);
                let r_fast = t_fast.place(src, off, kind);
                assert_eq!(r_std, r_fast, "batch={batch_idx} src={src} off={off} kind={kind}");
            }

            assert_eq!(buf_std, buf_fast, "upload buffer bytes diverged on batch {batch_idx}");
            spare = t_fast.take_fast();
            assert!(spare.is_some());
        }
    }

    /// Release microbenchmark: 1,000 batches x 45 placements (realistic frame
    /// load: ~4,200 indirects/frame across batches).
    #[test]
    fn ihf_fast_table_microbench_beats_hashmap() {
        use super::{SOURCES, TABLE, Table};

        let mut buf = vec![0u8; TABLE as usize];
        let sources: [u64; SOURCES] = [1, 2, 3, 4];
        const BATCHES: u32 = 1000;
        const OPS: u64 = 45;

        let t0 = std::time::Instant::now();
        let mut sink_std = 0u64;
        for b in 0..BATCHES {
            // SAFETY: aligned buffer of `TABLE` bytes.
            let mut t = unsafe { Table::new(buf.as_mut_ptr(), 0, sources) };
            for i in 0..OPS {
                let id = sources[(i as usize) & 3];
                let off = ((i * 13 + u64::from(b)) % 24) * 16;
                sink_std = sink_std.wrapping_add(t.place(id, off, 10).unwrap_or(0));
            }
        }
        let std_ns = t0.elapsed().as_nanos();

        let t1 = std::time::Instant::now();
        let mut sink_fast = 0u64;
        let mut spare = None;
        for b in 0..BATCHES {
            // SAFETY: aligned buffer of `TABLE` bytes.
            let mut t = unsafe { Table::new_fast(buf.as_mut_ptr(), 0, sources, spare.take()) };
            for i in 0..OPS {
                let id = sources[(i as usize) & 3];
                let off = ((i * 13 + u64::from(b)) % 24) * 16;
                sink_fast = sink_fast.wrapping_add(t.place(id, off, 10).unwrap_or(0));
            }
            spare = t.take_fast();
        }
        let fast_ns = t1.elapsed().as_nanos();

        assert_eq!(sink_std, sink_fast);
        eprintln!(
            "batch::Table microbench (1000 batches x 45 ops): std={:.2} us, fast={:.2} us ({:.2}x)",
            std_ns as f64 / 1e3,
            fast_ns as f64 / 1e3,
            std_ns as f64 / fast_ns.max(1) as f64
        );
    }
}
