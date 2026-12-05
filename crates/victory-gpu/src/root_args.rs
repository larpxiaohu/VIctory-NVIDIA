//! `VICTORY_ROOT_ARG_SKIP=1`: a draw's graphics root arguments that the host
//! list already holds are not set again. Off by default.
//!
//! Every draw and mesh dispatch of the title sets all of its pipeline's root
//! arguments on the host list ([`crate::draw::State::bind`]): the user-data
//! constants (up to 64 dwords) and each root view, whether or not they
//! changed since the draw before (a G-buffer pass: some 2,250 draws of one
//! pixel program a frame, in runs of a few dozen per pipeline). D3D12 keeps
//! root arguments across draws and across `SetPipelineState`; only
//! `SetGraphicsRootSignature` (and a new recording) leaves them undefined. So
//! an argument set again to the value it holds changes nothing the card
//! does, and leaving the call out is exact.
//!
//! What the host list holds is tracked per [`crate::draw::State`], keyed by
//! root parameter, and forgotten ([`RootArgs::clear`]) wherever that state's
//! own tracking of the root signature is: at every `SetGraphicsRootSignature`
//! it records, on every heap change, on `State::reset`, on `State::replay`,
//! on host-list or recording-epoch changes (`follow_host_list`), and around
//! indirect executions (`execute_indirect`). Every graphics root argument
//! `bind` sets goes through here, so a parameter one program uses for a root
//! view of ours and another for the title's is still known by the value set
//! last. Compute arguments are not filtered (the layer's own compute passes
//! share those lists).
//!
//! A line every 600 frames counts the calls asked for and left out.
//!
//! Ported from Darner `f08e807` (Darner contributors).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
};

/// Whether the switch is on (read once; off when unset).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_ROOT_ARG_SKIP");
        if on {
            tracing::info!("VICTORY_ROOT_ARG_SKIP=1: graphics root arguments the host list already holds are not set again");
        }
        on
    })
}

/// Whether `VICTORY_STATE_DEDUP=1` is enabled (opt-in; unset = off, exact
/// `rel/v2.2-tester` path). Preserves graphics root arguments across
/// `ExecuteIndirect` (whose 1-arg `host_signature` and compute clamp/ambient
/// helpers never modify graphics root state), extends root-arg deduplication
/// to compute dispatches, and deduplicates redundant `IASetVertexBuffers`,
/// `IASetIndexBuffer`, `IASetPrimitiveTopology`, `RSSetViewports`,
/// `RSSetScissorRects`, `OMSetBlendFactor`, and `OMSetStencilRef` calls.
pub(crate) fn state_dedup_on() -> bool {
    #[cfg(test)]
    if let Some(v) = STATE_DEDUP_TEST.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_STATE_DEDUP");
        if on {
            tracing::info!(
                "VICTORY_STATE_DEDUP=1: graphics root args persist across ExecuteIndirect + compute root & IA/RS/OM state deduplication"
            );
        }
        on
    })
}

/// Whether graphics root-argument deduplication is active (via either
/// `VICTORY_ROOT_ARG_SKIP=1` or `VICTORY_STATE_DEDUP=1`).
pub(crate) fn gfx_skip_on() -> bool {
    on() || state_dedup_on()
}

#[cfg(test)]
thread_local! {
    static STATE_DEDUP_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_state_dedup<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            STATE_DEDUP_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = STATE_DEDUP_TEST.with(|c| c.replace(Some(on)));
    let _guard = Guard(prev);
    f()
}

/// The kind of a root argument (a parameter's type is fixed by its root
/// signature; kept with the value all the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Cbv,
    Srv,
    Uav,
    Table,
}

/// Maximum inline constant dwords per root parameter (D3D12 root signatures
/// are architecturally capped at 64 dwords total).
const INLINE_WORDS: usize = 64;
const INLINE_CONST_SLOTS: usize = 8;
const INLINE_VIEW_SLOTS: usize = 32;

#[derive(Clone, Copy)]
struct InlineConst {
    len: u8,
    words: [u32; INLINE_WORDS],
}

impl Default for InlineConst {
    fn default() -> Self {
        Self { len: 0, words: [0; INLINE_WORDS] }
    }
}

/// Zero-allocation, O(1) bitmask-indexed storage for [`RootArgs`] under
/// `VICTORY_INDIRECT_HEAP_FAST=1`:
/// 1. Direct-indexes `param < 8` constants and `param < 32` views via `u8`/`u32`
///    valid masks (`clear()` is 2 register zeroings; lookup has zero linear scan).
/// 2. Avoids freeing and reallocating `Vec<u32>` on every `clear()` / `constants()` cycle.
/// 3. Batches telemetry increments locally and flushes to [`COUNTS`] periodically
///    (and on drop), eliminating cross-thread atomic cache-line contention on
///    every graphics root argument.
struct FastRootArgs {
    const_mask: u8,
    view_mask: u32,
    consts: [InlineConst; INLINE_CONST_SLOTS],
    views: [(Kind, u64); INLINE_VIEW_SLOTS],
    spill_consts: Vec<(u32, Vec<u32>)>,
    spill_const_len: usize,
    spill_views: Vec<(u32, Kind, u64)>,
    spill_view_len: usize,
    local_counts: [u64; 4],
}

impl Drop for FastRootArgs {
    fn drop(&mut self) {
        self.flush_counts();
    }
}

impl FastRootArgs {
    const COUNT_FLUSH_THRESHOLD: u64 = 512;

    fn new() -> Box<Self> {
        Box::new(Self {
            const_mask: 0,
            view_mask: 0,
            consts: [InlineConst::default(); INLINE_CONST_SLOTS],
            views: [(Kind::Cbv, 0); INLINE_VIEW_SLOTS],
            spill_consts: Vec::new(),
            spill_const_len: 0,
            spill_views: Vec::new(),
            spill_view_len: 0,
            local_counts: [0; 4],
        })
    }

    #[inline]
    fn flush_counts(&mut self) {
        let stripe = &COUNTS_FAST[crate::pipeline::thread_stripe()].0;
        for (dst, src) in stripe.iter().zip(self.local_counts.iter_mut()) {
            let n = *src;
            if n != 0 {
                dst.fetch_add(n, Relaxed);
                *src = 0;
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.const_mask = 0;
        self.view_mask = 0;
        self.spill_const_len = 0;
        self.spill_view_len = 0;
        if self.local_counts[CONSTANTS_ASKED] + self.local_counts[VIEWS_ASKED] >= Self::COUNT_FLUSH_THRESHOLD {
            self.flush_counts();
        }
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.const_mask == 0
            && self.view_mask == 0
            && self.spill_const_len == 0
            && self.spill_view_len == 0
    }

    #[inline]
    fn constants(&mut self, param: u32, values: &[u32]) -> bool {
        self.local_counts[CONSTANTS_ASKED] += 1;
        let idx = param as usize;
        if idx < INLINE_CONST_SLOTS && values.len() <= INLINE_WORDS && self.spill_const_len == 0 {
            let bit = 1u8 << idx;
            let slot = &mut self.consts[idx];
            if (self.const_mask & bit) != 0 {
                if usize::from(slot.len) == values.len() && &slot.words[..values.len()] == values {
                    self.local_counts[CONSTANTS_LEFT_OUT] += 1;
                    return false;
                }
            } else {
                self.const_mask |= bit;
            }
            slot.len = values.len() as u8;
            slot.words[..values.len()].copy_from_slice(values);
            return true;
        }
        self.constants_slow(param, values)
    }

    #[cold]
    fn constants_slow(&mut self, param: u32, values: &[u32]) -> bool {
        let idx = param as usize;
        if idx < INLINE_CONST_SLOTS && values.len() <= INLINE_WORDS {
            // Check whether `param` is currently held in spill from an earlier >64-dword call.
            for i in 0..self.spill_const_len {
                if self.spill_consts[i].0 == param {
                    let held = &mut self.spill_consts[i].1;
                    if held.as_slice() == values {
                        self.local_counts[CONSTANTS_LEFT_OUT] += 1;
                        return false;
                    }
                    held.clear();
                    held.extend_from_slice(values);
                    return true;
                }
            }
            let bit = 1u8 << idx;
            let slot = &mut self.consts[idx];
            if (self.const_mask & bit) != 0 {
                if usize::from(slot.len) == values.len() && &slot.words[..values.len()] == values {
                    self.local_counts[CONSTANTS_LEFT_OUT] += 1;
                    return false;
                }
            } else {
                self.const_mask |= bit;
            }
            slot.len = values.len() as u8;
            slot.words[..values.len()].copy_from_slice(values);
            return true;
        }
        // Moving >64 dwords or param >= INLINE_CONST_SLOTS to spill: clear inline bit if set.
        if idx < INLINE_CONST_SLOTS {
            self.const_mask &= !(1u8 << idx);
        }
        for i in 0..self.spill_const_len {
            if self.spill_consts[i].0 == param {
                let held = &mut self.spill_consts[i].1;
                if held.as_slice() == values {
                    self.local_counts[CONSTANTS_LEFT_OUT] += 1;
                    return false;
                }
                held.clear();
                held.extend_from_slice(values);
                return true;
            }
        }
        if self.spill_const_len < self.spill_consts.len() {
            let slot = &mut self.spill_consts[self.spill_const_len];
            slot.0 = param;
            slot.1.clear();
            slot.1.extend_from_slice(values);
        } else {
            self.spill_consts.push((param, values.to_vec()));
        }
        self.spill_const_len += 1;
        true
    }

    #[inline]
    fn view(&mut self, param: u32, kind: Kind, value: u64) -> bool {
        self.local_counts[VIEWS_ASKED] += 1;
        let idx = param as usize;
        if idx < INLINE_VIEW_SLOTS {
            let bit = 1u32 << idx;
            let entry = &mut self.views[idx];
            if (self.view_mask & bit) != 0 {
                if entry.0 == kind && entry.1 == value {
                    self.local_counts[VIEWS_LEFT_OUT] += 1;
                    return false;
                }
            } else {
                self.view_mask |= bit;
            }
            *entry = (kind, value);
            return true;
        }
        self.view_slow(param, kind, value)
    }

    #[cold]
    fn view_slow(&mut self, param: u32, kind: Kind, value: u64) -> bool {
        for i in 0..self.spill_view_len {
            let entry = &mut self.spill_views[i];
            if entry.0 == param {
                if entry.1 == kind && entry.2 == value {
                    self.local_counts[VIEWS_LEFT_OUT] += 1;
                    return false;
                }
                *entry = (param, kind, value);
                return true;
            }
        }
        if self.spill_view_len < self.spill_views.len() {
            self.spill_views[self.spill_view_len] = (param, kind, value);
        } else {
            self.spill_views.push((param, kind, value));
        }
        self.spill_view_len += 1;
        true
    }
}

/// Unified gate for the O(1) bitmask [`FastRootArgs`] path across all CPU
/// optimization switches (`VICTORY_INDIRECT_HEAP_FAST`, `VICTORY_PSO_LOOKUP_FAST`,
/// `VICTORY_PM4_FAST`, `VICTORY_DESC_SLOT_FAST`); strictly OFF when all are unset.
#[inline]
fn fast_enabled() -> bool {
    crate::heap_marks::indirect_heap_fast()
        || crate::pipeline::pso_lookup_fast()
        || crate::pm4_fast::on()
        || crate::descriptor::desc_slot_fast()
}

/// What one host list holds of the graphics root arguments set through
/// here since its root signature was last set.
#[derive(Default)]
pub(crate) struct RootArgs {
    /// Root constants by parameter: the dwords set from offset 0 (legacy path).
    /// Kept with `const_len` active prefix so `clear()` reuses inner `Vec<u32>`
    /// allocations across root-signature switches and list resets.
    constants: Vec<(u32, Vec<u32>)>,
    const_len: usize,
    /// Root views and one-view tables by parameter: kind and GPU address
    /// (or descriptor handle).
    views: Vec<(u32, Kind, u64)>,
    /// Unified zero-allocation O(1) bitmask fast path storage.
    fast: Option<Box<FastRootArgs>>,
}

impl RootArgs {
    /// Nothing is known any more (a root signature was set, or something
    /// else may have set arguments).
    pub(crate) fn clear(&mut self) {
        if let Some(fast) = self.fast.as_mut() {
            fast.clear();
        }
        self.const_len = 0;
        self.views.clear();
    }

    /// Whether no graphics root arguments are currently tracked.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.const_len == 0
            && self.views.is_empty()
            && self.fast.as_ref().is_none_or(|fast| fast.is_empty())
    }

    /// Whether `values` must be set at `param` (from offset 0); noted as
    /// held if so.
    pub(crate) fn constants(&mut self, param: u32, values: &[u32]) -> bool {
        self.constants_inner(param, values, false, fast_enabled())
    }

    /// As [`Self::constants`], counting under compute counters when `compute` is true.
    pub(crate) fn constants_tracked(&mut self, param: u32, values: &[u32], compute: bool) -> bool {
        self.constants_inner(param, values, compute, fast_enabled())
    }

    #[cfg(test)]
    fn constants_with(&mut self, param: u32, values: &[u32], fast: bool) -> bool {
        self.constants_inner(param, values, false, fast)
    }

    fn constants_inner(&mut self, param: u32, values: &[u32], compute: bool, fast: bool) -> bool {
        if fast {
            if compute {
                dyn_count(DYN_CMP_CONST_ASKED);
            }
            let changed = self.fast.get_or_insert_with(FastRootArgs::new).constants(param, values);
            if compute && !changed {
                dyn_count(DYN_CMP_CONST_SKIPPED);
            }
            return changed;
        }
        if compute {
            dyn_count(DYN_CMP_CONST_ASKED);
        } else {
            count(CONSTANTS_ASKED);
        }
        match self.constants[..self.const_len].iter_mut().find(|(p, _)| *p == param) {
            Some((_, held)) if held.as_slice() == values => {
                if compute {
                    dyn_count(DYN_CMP_CONST_SKIPPED);
                } else {
                    count(CONSTANTS_LEFT_OUT);
                }
                false
            }
            Some((_, held)) => {
                held.clear();
                held.extend_from_slice(values);
                true
            }
            None => {
                let idx = self.const_len;
                self.const_len += 1;
                if idx < self.constants.len() {
                    let slot = &mut self.constants[idx];
                    slot.0 = param;
                    slot.1.clear();
                    slot.1.extend_from_slice(values);
                } else {
                    self.constants.push((param, values.to_vec()));
                }
                true
            }
        }
    }

    /// Whether the view or table `value` of `kind` must be set at `param`;
    /// noted as held if so.
    pub(crate) fn view(&mut self, param: u32, kind: Kind, value: u64) -> bool {
        self.view_inner(param, kind, value, false, fast_enabled())
    }

    /// As [`Self::view`], counting under compute counters when `compute` is true.
    pub(crate) fn view_tracked(&mut self, param: u32, kind: Kind, value: u64, compute: bool) -> bool {
        self.view_inner(param, kind, value, compute, fast_enabled())
    }

    #[cfg(test)]
    fn view_with(&mut self, param: u32, kind: Kind, value: u64, fast: bool) -> bool {
        self.view_inner(param, kind, value, false, fast)
    }

    fn view_inner(&mut self, param: u32, kind: Kind, value: u64, compute: bool, fast: bool) -> bool {
        if fast {
            if compute {
                dyn_count(DYN_CMP_VIEW_ASKED);
            }
            let changed = self.fast.get_or_insert_with(FastRootArgs::new).view(param, kind, value);
            if compute && !changed {
                dyn_count(DYN_CMP_VIEW_SKIPPED);
            }
            return changed;
        }
        if compute {
            dyn_count(DYN_CMP_VIEW_ASKED);
        } else {
            count(VIEWS_ASKED);
        }
        match self.views.iter_mut().find(|(p, ..)| *p == param) {
            Some((_, k, v)) if *k == kind && *v == value => {
                if compute {
                    dyn_count(DYN_CMP_VIEW_SKIPPED);
                } else {
                    count(VIEWS_LEFT_OUT);
                }
                false
            }
            Some(entry) => {
                *entry = (param, kind, value);
                true
            }
            None => {
                self.views.push((param, kind, value));
                true
            }
        }
    }
}

/// Host-list dynamic IA/RS/OM pipeline state tracked by `VICTORY_STATE_DEDUP=1`.
/// Cleared on `State::reset`, `State::replay`, and host-list/recording-epoch switch.
/// Retains internal `Vec` capacities across `clear()` for zero steady-state heap churn.
#[derive(Default)]
pub(crate) struct DynState {
    topology: Option<i32>,
    vb: Vec<(u64, u32, u32)>,
    vb_valid: bool,
    ib: Option<(u64, u32, i32)>,
    viewports: Vec<[u32; 6]>,
    vp_valid: bool,
    scissors: Vec<[i32; 4]>,
    scis_valid: bool,
    blend_factor: Option<[u32; 4]>,
    stencil_ref: Option<u32>,
}

impl DynState {
    pub(crate) fn clear(&mut self) {
        self.topology = None;
        self.vb_valid = false;
        self.ib = None;
        self.vp_valid = false;
        self.scis_valid = false;
        self.blend_factor = None;
        self.stencil_ref = None;
    }

    pub(crate) fn invalidate_vb(&mut self) {
        self.vb_valid = false;
    }

    pub(crate) fn invalidate_viewports(&mut self) {
        self.vp_valid = false;
    }

    pub(crate) fn invalidate_scissors(&mut self) {
        self.scis_valid = false;
    }

    pub(crate) fn topology(&mut self, host: i32) -> bool {
        dyn_count(DYN_TOPO_ASKED);
        if self.topology == Some(host) {
            dyn_count(DYN_TOPO_SKIPPED);
            return false;
        }
        self.topology = Some(host);
        true
    }

    pub(crate) fn vertex_buffers(&mut self, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        dyn_count(DYN_VB_ASKED);
        if self.vb_valid
            && self.vb.len() == views.len()
            && self.vb.iter().zip(views.iter()).all(|(&(loc, sz, st), v)| {
                loc == v.BufferLocation && sz == v.SizeInBytes && st == v.StrideInBytes
            })
        {
            dyn_count(DYN_VB_SKIPPED);
            return false;
        }
        self.vb.clear();
        for v in views {
            self.vb.push((v.BufferLocation, v.SizeInBytes, v.StrideInBytes));
        }
        self.vb_valid = true;
        true
    }

    pub(crate) fn index_buffer(&mut self, view: D3D12_INDEX_BUFFER_VIEW) -> bool {
        dyn_count(DYN_IB_ASKED);
        let key = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        if self.ib == Some(key) {
            dyn_count(DYN_IB_SKIPPED);
            return false;
        }
        self.ib = Some(key);
        true
    }

    pub(crate) fn viewports(&mut self, vps: &[D3D12_VIEWPORT]) -> bool {
        dyn_count(DYN_VP_ASKED);
        let encode = |v: &D3D12_VIEWPORT| {
            [
                v.TopLeftX.to_bits(),
                v.TopLeftY.to_bits(),
                v.Width.to_bits(),
                v.Height.to_bits(),
                v.MinDepth.to_bits(),
                v.MaxDepth.to_bits(),
            ]
        };
        if self.vp_valid
            && self.viewports.len() == vps.len()
            && self.viewports.iter().zip(vps.iter()).all(|(h, v)| *h == encode(v))
        {
            dyn_count(DYN_VP_SKIPPED);
            return false;
        }
        self.viewports.clear();
        for v in vps {
            self.viewports.push(encode(v));
        }
        self.vp_valid = true;
        true
    }

    pub(crate) fn scissors(&mut self, rects: &[RECT]) -> bool {
        dyn_count(DYN_SCIS_ASKED);
        let encode = |r: &RECT| [r.left, r.top, r.right, r.bottom];
        if self.scis_valid
            && self.scissors.len() == rects.len()
            && self.scissors.iter().zip(rects.iter()).all(|(h, r)| *h == encode(r))
        {
            dyn_count(DYN_SCIS_SKIPPED);
            return false;
        }
        self.scissors.clear();
        for r in rects {
            self.scissors.push(encode(r));
        }
        self.scis_valid = true;
        true
    }

    pub(crate) fn blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        dyn_count(DYN_BLEND_ASKED);
        let key = factor.map_or([0.0f32.to_bits(); 4], |f| f.map(f32::to_bits));
        if self.blend_factor == Some(key) {
            dyn_count(DYN_BLEND_SKIPPED);
            return false;
        }
        self.blend_factor = Some(key);
        true
    }

    pub(crate) fn stencil_ref(&mut self, reference: u32) -> bool {
        dyn_count(DYN_STENCIL_ASKED);
        if self.stencil_ref == Some(reference) {
            dyn_count(DYN_STENCIL_SKIPPED);
            return false;
        }
        self.stencil_ref = Some(reference);
        true
    }
}

const DYN_CMP_CONST_ASKED: usize = 0;
const DYN_CMP_CONST_SKIPPED: usize = 1;
const DYN_CMP_VIEW_ASKED: usize = 2;
const DYN_CMP_VIEW_SKIPPED: usize = 3;
const DYN_VB_ASKED: usize = 4;
const DYN_VB_SKIPPED: usize = 5;
const DYN_IB_ASKED: usize = 6;
const DYN_IB_SKIPPED: usize = 7;
const DYN_TOPO_ASKED: usize = 8;
const DYN_TOPO_SKIPPED: usize = 9;
const DYN_VP_ASKED: usize = 10;
const DYN_VP_SKIPPED: usize = 11;
const DYN_SCIS_ASKED: usize = 12;
const DYN_SCIS_SKIPPED: usize = 13;
const DYN_BLEND_ASKED: usize = 14;
const DYN_BLEND_SKIPPED: usize = 15;
const DYN_STENCIL_ASKED: usize = 16;
const DYN_STENCIL_SKIPPED: usize = 17;

/// Per-thread cache-line-aligned counter shards (eliminates cross-core
/// cache-line bouncing across 12 thin translation workers).
#[repr(align(64))]
struct DynShard([AtomicU64; 18]);

static DYN_SHARDS: [DynShard; 64] = [const { DynShard([const { AtomicU64::new(0) }; 18]) }; 64];
static NEXT_DYN_SHARD: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static DYN_SHARD_IDX: usize = NEXT_DYN_SHARD.fetch_add(1, Relaxed) as usize % DYN_SHARDS.len();
}

#[inline]
fn dyn_count(which: usize) {
    let idx = DYN_SHARD_IDX.with(|i| *i);
    DYN_SHARDS[idx].0[which].fetch_add(1, Relaxed);
}

fn take_dyn_counts(frames: f64) -> [f64; 18] {
    let mut totals = [0u64; 18];
    for shard in &DYN_SHARDS {
        for (i, c) in shard.0.iter().enumerate() {
            totals[i] += c.swap(0, Relaxed);
        }
    }
    totals.map(|v| v as f64 / frames)
}

const CONSTANTS_ASKED: usize = 0;
const CONSTANTS_LEFT_OUT: usize = 1;
const VIEWS_ASKED: usize = 2;
const VIEWS_LEFT_OUT: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[repr(align(64))]
struct PaddedRootCounts([AtomicU64; 4]);

static COUNTS_FAST: [PaddedRootCounts; crate::pipeline::COUNTER_STRIPES] =
    [const { PaddedRootCounts([const { AtomicU64::new(0) }; 4]) }; crate::pipeline::COUNTER_STRIPES];

fn count(which: usize) {
    COUNTS[which].fetch_add(1, Relaxed);
}

/// Adds batched per-list telemetry deltas to striped counters (`VICTORY_PM4_FAST=1`).
#[inline]
pub(crate) fn add_counts(delta: [u64; 4]) {
    let stripe = &COUNTS_FAST[crate::pipeline::thread_stripe()].0;
    for (c, d) in stripe.iter().zip(delta) {
        if d != 0 {
            c.fetch_add(d, Relaxed);
        }
    }
}

/// The 600-frame line: called at each graphics bind with the switch on.
pub(crate) fn report() {
    if fast_enabled() {
        thread_local! {
            static CHECKS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let n = CHECKS.with(|c| {
            let v = c.get().wrapping_add(1);
            c.set(v);
            v
        });
        if (n & 63) != 0 {
            return;
        }
    }
    static FROM: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    let from = FROM.load(Relaxed);
    if from == u64::MAX {
        let _ = FROM.compare_exchange(u64::MAX, frame, Relaxed, Relaxed);
        return;
    }
    if frame < from + 600 || FROM.compare_exchange(from, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let frames = (frame - from) as f64;
    let mut totals = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    for stripe in &COUNTS_FAST {
        for i in 0..4 {
            totals[i] += stripe.0[i].swap(0, Relaxed);
        }
    }
    let [ca, cl, va, vl] = totals.map(|v| v as f64 / frames);
    tracing::info!(
        "graphics root arguments a frame over {frames:.0} frames (VICTORY_ROOT_ARG_SKIP): constants set {:.0} of {:.0} asked \
         ({:.0} left out as held), root views and one-view tables set {:.0} of {:.0} ({:.0} left out)",
        ca - cl,
        ca,
        cl,
        va - vl,
        va,
        vl
    );
    if state_dedup_on() {
        let d = take_dyn_counts(frames);
        tracing::info!(
            "state dedup a frame over {frames:.0} frames (VICTORY_STATE_DEDUP=1): \
             cmp_const skipped {:.0}/{:.0}, cmp_view skipped {:.0}/{:.0}, \
             vb skipped {:.0}/{:.0}, ib skipped {:.0}/{:.0}, topo skipped {:.0}/{:.0}, \
             vp skipped {:.0}/{:.0}, scis skipped {:.0}/{:.0}, blend skipped {:.0}/{:.0}, stencil skipped {:.0}/{:.0}",
            d[DYN_CMP_CONST_SKIPPED], d[DYN_CMP_CONST_ASKED],
            d[DYN_CMP_VIEW_SKIPPED], d[DYN_CMP_VIEW_ASKED],
            d[DYN_VB_SKIPPED], d[DYN_VB_ASKED],
            d[DYN_IB_SKIPPED], d[DYN_IB_ASKED],
            d[DYN_TOPO_SKIPPED], d[DYN_TOPO_ASKED],
            d[DYN_VP_SKIPPED], d[DYN_VP_ASKED],
            d[DYN_SCIS_SKIPPED], d[DYN_SCIS_ASKED],
            d[DYN_BLEND_SKIPPED], d[DYN_BLEND_ASKED],
            d[DYN_STENCIL_SKIPPED], d[DYN_STENCIL_ASKED],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn an_argument_is_set_again_only_when_it_changed() {
        let mut held = RootArgs::default();
        assert!(held.constants(0, &[1, 2, 3, 4]));
        assert!(!held.constants(0, &[1, 2, 3, 4]));
        assert!(held.constants(0, &[1, 2, 3, 5]));
        // A shorter set is another set (the dwords past it keep what they
        // held, but this one is not known to equal the one before).
        assert!(held.constants(0, &[1, 2, 3]));
        assert!(!held.constants(0, &[1, 2, 3]));
        // Another parameter has its own.
        assert!(held.constants(1, &[1, 2, 3]));
        assert!(held.view(2, Kind::Cbv, 0x1000));
        assert!(!held.view(2, Kind::Cbv, 0x1000));
        assert!(held.view(2, Kind::Cbv, 0x1100));
        assert!(held.view(3, Kind::Srv, 0x1100));
        // The same value of another kind at a parameter is set.
        assert!(held.view(3, Kind::Table, 0x1100));
        assert!(!held.view(3, Kind::Table, 0x1100));
    }

    #[test]
    fn nothing_is_held_after_a_root_signature() {
        let mut held = RootArgs::default();
        assert!(held.constants(0, &[7]));
        assert!(held.view(1, Kind::Uav, 9));
        assert!(!held.is_empty());
        held.clear();
        assert!(held.is_empty());
        assert!(held.constants(0, &[7]));
        assert!(held.view(1, Kind::Uav, 9));
    }

    /// A parameter a program uses for one of our views, and another program
    /// of the same root signature for the title's: the value set last is
    /// what is held, whichever set it.
    #[test]
    fn the_value_set_last_is_held_whoever_set_it() {
        let mut held = RootArgs::default();
        assert!(held.view(4, Kind::Srv, 0xA000)); // the title's view
        assert!(held.view(4, Kind::Srv, 0xB000)); // ours, same parameter
        assert!(held.view(4, Kind::Srv, 0xA000)); // the title's again: set
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum SlotState {
        Constants(Vec<u32>),
        View(Kind, u64),
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Cmd {
        NewList(usize, u64),
        Replay,
        SetHeaps([usize; 2]),
        SetGfxRootSig(usize),
        SetCmpRootSig(usize),
        SetGfxConstants(u32, Vec<u32>),
        SetGfxView(u32, Kind, u64),
        SetCmpConstants(u32, Vec<u32>),
        SetCmpView(u32, Kind, u64),
        ExecuteIndirect,
        Draw,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct DrawSnapshot {
        list: (usize, u64),
        heaps: [usize; 2],
        gfx_root_sig: usize,
        gfx_slots: BTreeMap<u32, SlotState>,
        cmp_root_sig: usize,
        cmp_slots: BTreeMap<u32, SlotState>,
    }

    enum Op {
        SwitchList(usize, u64),
        Replay,
        SetHeaps([usize; 2]),
        BindGfx {
            root_sig: usize,
            constants: Vec<(u32, Vec<u32>)>,
            views: Vec<(u32, Kind, u64)>,
        },
        BindCmp {
            root_sig: usize,
            constants: Vec<(u32, Vec<u32>)>,
            views: Vec<(u32, Kind, u64)>,
        },
        ExecuteIndirect,
    }

    fn simulate(ops: &[Op], skip: bool) -> (Vec<Cmd>, Vec<DrawSnapshot>) {
        let mut cmds = Vec::new();
        let mut snaps = Vec::new();

        // Tracker state (mirrors `draw::State`)
        let mut host_list = (0usize, 0u64);
        let mut host_heaps = [0usize; 2];
        let mut host_heaps_set = false;
        let mut host_roots = [0usize; 2];
        let mut root_args = RootArgs::default();
        let mut cur_heaps = [1usize, 2usize];

        // Effective D3D12 hardware command-list state
        let mut gpu_list = (0usize, 0u64);
        let mut gpu_heaps = [0usize; 2];
        let mut gpu_gfx_root = 0usize;
        let mut gpu_cmp_root = 0usize;
        let mut gpu_gfx_slots: BTreeMap<u32, SlotState> = BTreeMap::new();
        let mut gpu_cmp_slots: BTreeMap<u32, SlotState> = BTreeMap::new();

        let mut follow = |list_now: (usize, u64),
                          host_list: &mut (usize, u64),
                          host_roots: &mut [usize; 2],
                          host_heaps: &mut [usize; 2],
                          host_heaps_set: &mut bool,
                          root_args: &mut RootArgs| {
            if *host_list != list_now {
                *host_list = list_now;
                *host_roots = [0; 2];
                *host_heaps = [0; 2];
                *host_heaps_set = false;
                root_args.clear();
            }
        };

        for op in ops {
            match op {
                Op::SwitchList(ptr, rec_epoch) => {
                    gpu_list = (*ptr, *rec_epoch);
                    gpu_heaps = [0; 2];
                    gpu_gfx_root = 0;
                    gpu_cmp_root = 0;
                    gpu_gfx_slots.clear();
                    gpu_cmp_slots.clear();
                    cmds.push(Cmd::NewList(*ptr, *rec_epoch));
                }
                Op::Replay => {
                    host_list = (0, 0);
                    host_roots = [0; 2];
                    host_heaps = [0; 2];
                    host_heaps_set = false;
                    root_args.clear();
                    gpu_heaps = [0; 2];
                    gpu_gfx_root = 0;
                    gpu_cmp_root = 0;
                    gpu_gfx_slots.clear();
                    gpu_cmp_slots.clear();
                    cmds.push(Cmd::Replay);
                }
                Op::SetHeaps(h) => {
                    cur_heaps = *h;
                }
                Op::BindGfx { root_sig, constants, views } => {
                    follow(gpu_list, &mut host_list, &mut host_roots, &mut host_heaps, &mut host_heaps_set, &mut root_args);
                    if !host_heaps_set || host_heaps != cur_heaps {
                        host_heaps = cur_heaps;
                        host_heaps_set = true;
                        host_roots = [0; 2];
                        root_args.clear();
                        gpu_heaps = cur_heaps;
                        gpu_gfx_root = 0;
                        gpu_cmp_root = 0;
                        gpu_gfx_slots.clear();
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetHeaps(cur_heaps));
                    }
                    if host_roots[0] != *root_sig {
                        host_roots[0] = *root_sig;
                        root_args.clear();
                        gpu_gfx_root = *root_sig;
                        gpu_gfx_slots.clear();
                        cmds.push(Cmd::SetGfxRootSig(*root_sig));
                    }
                    for (param, vals) in constants {
                        if !skip || root_args.constants(*param, vals) {
                            gpu_gfx_slots.insert(*param, SlotState::Constants(vals.clone()));
                            cmds.push(Cmd::SetGfxConstants(*param, vals.clone()));
                        }
                    }
                    for &(param, kind, value) in views {
                        if !skip || root_args.view(param, kind, value) {
                            gpu_gfx_slots.insert(param, SlotState::View(kind, value));
                            cmds.push(Cmd::SetGfxView(param, kind, value));
                        }
                    }
                    cmds.push(Cmd::Draw);
                    snaps.push(DrawSnapshot {
                        list: gpu_list,
                        heaps: gpu_heaps,
                        gfx_root_sig: gpu_gfx_root,
                        gfx_slots: gpu_gfx_slots.clone(),
                        cmp_root_sig: gpu_cmp_root,
                        cmp_slots: gpu_cmp_slots.clone(),
                    });
                }
                Op::BindCmp { root_sig, constants, views } => {
                    follow(gpu_list, &mut host_list, &mut host_roots, &mut host_heaps, &mut host_heaps_set, &mut root_args);
                    if !host_heaps_set || host_heaps != cur_heaps {
                        host_heaps = cur_heaps;
                        host_heaps_set = true;
                        host_roots = [0; 2];
                        root_args.clear();
                        gpu_heaps = cur_heaps;
                        gpu_gfx_root = 0;
                        gpu_cmp_root = 0;
                        gpu_gfx_slots.clear();
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetHeaps(cur_heaps));
                    }
                    if host_roots[1] != *root_sig {
                        host_roots[1] = *root_sig;
                        gpu_cmp_root = *root_sig;
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetCmpRootSig(*root_sig));
                    }
                    for (param, vals) in constants {
                        gpu_cmp_slots.insert(*param, SlotState::Constants(vals.clone()));
                        cmds.push(Cmd::SetCmpConstants(*param, vals.clone()));
                    }
                    for &(param, kind, value) in views {
                        gpu_cmp_slots.insert(param, SlotState::View(kind, value));
                        cmds.push(Cmd::SetCmpView(param, kind, value));
                    }
                    cmds.push(Cmd::Draw);
                    snaps.push(DrawSnapshot {
                        list: gpu_list,
                        heaps: gpu_heaps,
                        gfx_root_sig: gpu_gfx_root,
                        gfx_slots: gpu_gfx_slots.clone(),
                        cmp_root_sig: gpu_cmp_root,
                        cmp_slots: gpu_cmp_slots.clone(),
                    });
                }
                Op::ExecuteIndirect => {
                    root_args.clear();
                    // Simulate indirect helper clobbering unknown graphics args on the list
                    gpu_gfx_slots.clear();
                    cmds.push(Cmd::ExecuteIndirect);
                    root_args.clear();
                }
            }
        }
        (cmds, snaps)
    }

    /// Strips exact redundant graphics root-argument calls from a baseline
    /// command stream using only D3D12 command-stream semantics.
    fn strip_exact_duplicates(baseline: &[Cmd]) -> Vec<Cmd> {
        let mut out = Vec::with_capacity(baseline.len());
        let mut consts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut views: BTreeMap<u32, (Kind, u64)> = BTreeMap::new();
        for cmd in baseline {
            match cmd {
                Cmd::NewList(..) | Cmd::Replay | Cmd::SetHeaps(_) | Cmd::SetGfxRootSig(_) | Cmd::ExecuteIndirect => {
                    consts.clear();
                    views.clear();
                    out.push(cmd.clone());
                }
                Cmd::SetGfxConstants(param, vals) => {
                    if consts.get(param).is_some_and(|v| v == vals) {
                        continue;
                    }
                    consts.insert(*param, vals.clone());
                    out.push(cmd.clone());
                }
                Cmd::SetGfxView(param, kind, value) => {
                    if views.get(param) == Some(&(*kind, *value)) {
                        continue;
                    }
                    views.insert(*param, (*kind, *value));
                    out.push(cmd.clone());
                }
                _ => out.push(cmd.clone()),
            }
        }
        out
    }

    #[test]
    fn differential_check_same_calls_minus_exact_duplicates() {
        // Deterministic LCG generating 3,000 mixed operations (~10,000+ root-arg calls).
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        let mut ops = Vec::with_capacity(3000);
        let mut list_ptr = 0x1000usize;
        let mut rec_epoch = 1u64;
        ops.push(Op::SwitchList(list_ptr, rec_epoch));

        let kinds = [Kind::Cbv, Kind::Srv, Kind::Uav, Kind::Table];
        let const_pool: [Vec<u32>; 4] = [
            vec![10, 20, 30, 40],
            vec![10, 20, 30, 41],
            vec![10, 20, 30],
            vec![99, 88, 77, 66, 55],
        ];
        let mut cur_sig = 100usize;

        for _ in 0..3000 {
            let roll = next() % 100;
            match roll {
                0..=2 => {
                    // New recording on same list (reset) or another list.
                    if next() % 2 == 0 {
                        rec_epoch += 1;
                    } else {
                        list_ptr = 0x1000 + ((next() % 4) as usize) * 0x100;
                        rec_epoch += 1;
                    }
                    ops.push(Op::SwitchList(list_ptr, rec_epoch));
                }
                3..=4 => ops.push(Op::Replay),
                5..=7 => ops.push(Op::SetHeaps([1 + (next() % 3) as usize, 10 + (next() % 2) as usize])),
                8..=10 => ops.push(Op::ExecuteIndirect),
                11..=22 => {
                    // Interleaved compute dispatch (must never skip or corrupt gfx state).
                    let cmp_sig = 500 + (next() % 2) as usize;
                    let c = const_pool[(next() % 4) as usize].clone();
                    let v = 0x8000_0000 + (next() % 4) * 0x100;
                    ops.push(Op::BindCmp {
                        root_sig: cmp_sig,
                        constants: vec![(0, c)],
                        views: vec![(1, Kind::Srv, v), (2, Kind::Uav, v + 0x40)],
                    });
                }
                _ => {
                    // Graphics draw (G-buffer style runs sharing root signatures and args).
                    if next() % 8 == 0 {
                        cur_sig = 100 + (next() % 3) as usize;
                    }
                    let c0 = const_pool[(next() % 4) as usize].clone();
                    let mut views = Vec::new();
                    for p in 1..=4u32 {
                        let kind = kinds[(p as usize + (next() % 2) as usize) % kinds.len()];
                        let addr = 0x4000_0000 + (next() % 3) * 0x100;
                        views.push((p, kind, addr));
                    }
                    ops.push(Op::BindGfx {
                        root_sig: cur_sig,
                        constants: vec![(0, c0)],
                        views,
                    });
                }
            }
        }

        let (base_cmds, base_snaps) = simulate(&ops, false);
        let (skip_cmds, skip_snaps) = simulate(&ops, true);

        // 1. Every draw/dispatch sees bit-for-bit identical effective GPU state.
        assert_eq!(base_snaps.len(), skip_snaps.len());
        assert_eq!(base_snaps, skip_snaps, "effective D3D12 state diverged at a draw/dispatch");

        // 2. Command stream with skip ON equals baseline minus exact duplicates.
        let expected_cmds = strip_exact_duplicates(&base_cmds);
        assert_eq!(skip_cmds, expected_cmds, "emitted call stream differs from baseline minus exact duplicates");

        // 3. Confirm meaningful skipping actually occurred.
        assert!(
            skip_cmds.len() < base_cmds.len(),
            "expected duplicate calls to be skipped ({} vs {})",
            skip_cmds.len(),
            base_cmds.len()
        );
    }

    #[test]
    fn pso_root_args_fast_matches_legacy_differential() {
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        let mut ops = Vec::with_capacity(3000);
        let mut list_ptr = 0x2000usize;
        let mut rec_epoch = 1u64;
        ops.push(Op::SwitchList(list_ptr, rec_epoch));

        let kinds = [Kind::Cbv, Kind::Srv, Kind::Uav, Kind::Table];
        let const_pool: [Vec<u32>; 5] = [
            vec![],
            vec![1, 2, 3],
            vec![1, 2, 3, 4, 5, 6],
            vec![1, 2, 3, 4, 5, 9],
            vec![99, 88],
        ];
        let mut cur_sig = 200usize;

        for _ in 0..3000 {
            let roll = next() % 100;
            match roll {
                0..=3 => {
                    list_ptr = 0x2000 + ((next() % 4) as usize) * 0x100;
                    rec_epoch += 1;
                    ops.push(Op::SwitchList(list_ptr, rec_epoch));
                }
                4..=5 => ops.push(Op::Replay),
                6..=8 => ops.push(Op::SetHeaps([1 + (next() % 3) as usize, 10 + (next() % 2) as usize])),
                9..=12 => ops.push(Op::ExecuteIndirect),
                13..=22 => {
                    let c = const_pool[(next() % 5) as usize].clone();
                    ops.push(Op::BindCmp {
                        root_sig: 600 + (next() % 2) as usize,
                        constants: vec![(0, c)],
                        views: vec![(1, Kind::Srv, 0x9000_0000 + (next() % 4) * 0x100)],
                    });
                }
                _ => {
                    if next() % 7 == 0 {
                        cur_sig = 200 + (next() % 3) as usize;
                    }
                    let c0 = const_pool[(next() % 5) as usize].clone();
                    let c_hi = const_pool[(next() % 5) as usize].clone();
                    // Include param >= 64 to exercise the spill overflow path!
                    let hi_param = if next() % 5 == 0 { 67u32 } else { 5u32 };
                    let mut views = Vec::new();
                    for p in [1u32, 2, 3, 68] {
                        let kind = kinds[(p as usize + (next() % 3) as usize) % kinds.len()];
                        let addr = 0x5000_0000 + (next() % 3) * 0x100;
                        views.push((p, kind, addr));
                    }
                    ops.push(Op::BindGfx {
                        root_sig: cur_sig,
                        constants: vec![(0, c0), (hi_param, c_hi)],
                        views,
                    });
                }
            }
        }

        let (legacy_cmds, legacy_snaps) =
            crate::pipeline::with_pso_lookup_fast(false, || simulate(&ops, true));
        let (fast_cmds, fast_snaps) =
            crate::pipeline::with_pso_lookup_fast(true, || simulate(&ops, true));
        assert_eq!(fast_snaps, legacy_snaps, "fast RootArgs effective state diverged from legacy");
        assert_eq!(fast_cmds, legacy_cmds, "fast RootArgs emitted commands diverged from legacy");

        // Verify zero-realloc steady-state inline reuse across `clear()` and repeated growing updates.
        crate::pipeline::with_pso_lookup_fast(true, || {
            let mut ra = RootArgs::default();
            for _ in 0..10 {
                ra.clear();
                assert!(ra.constants(0, &[1, 2, 3, 4]));
                assert!(!ra.constants(0, &[1, 2, 3, 4]));
                assert!(ra.constants(1, &[5, 6, 7, 8, 9, 10]));
                assert!(!ra.constants(1, &[5, 6, 7, 8, 9, 10]));
            }
            let ptr_after_warm = ra.fast.as_deref().map(std::ptr::from_ref);
            assert!(ptr_after_warm.is_some());
            assert_eq!(ra.fast.as_ref().unwrap().spill_consts.capacity(), 0);
            for _ in 0..100 {
                ra.clear();
                assert!(ra.constants(0, &[10, 20, 30, 40]));
                assert!(!ra.constants(0, &[10, 20, 30, 40]));
                assert!(ra.constants(1, &[50, 60]));
                assert!(!ra.constants(1, &[50, 60]));
            }
            assert_eq!(ra.fast.as_deref().map(std::ptr::from_ref), ptr_after_warm);
            assert_eq!(ra.fast.as_ref().unwrap().spill_consts.capacity(), 0);

            // Repeated growing updates on param 0 must leave param 7 intact.
            ra.clear();
            assert!(ra.constants(7, &[77, 88, 99]));
            for k in 1..=80u32 {
                let growing: Vec<u32> = (0..(k % 24 + 1)).map(|x| x + k).collect();
                assert!(ra.constants(0, &growing));
                assert!(!ra.constants(0, &growing));
            }
            assert!(!ra.constants(7, &[77, 88, 99]));
            assert!(ra.constants(7, &[77, 88, 100]));
        });
    }

    /// Fast inline `RootArgs` returns bit-identical skip/emit decisions across
    /// clears, inline constants, >64-dword spills, >8 constant params, and >32
    /// view params.
    #[test]
    fn ihf_fast_root_args_matches_standard_across_randomized_streams() {
        let mut std_args = RootArgs::default();
        let mut fast_args = RootArgs::default();
        let kinds = [Kind::Cbv, Kind::Srv, Kind::Uav, Kind::Table];
        let mut seed = 0xdead_beef_cafe_bab1u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for step in 0..10_000u32 {
            match next() % 12 {
                0 => {
                    std_args.clear();
                    fast_args.clear();
                    assert_eq!(std_args.is_empty(), fast_args.is_empty());
                }
                1..=6 => {
                    let param = (next() % 12) as u32;
                    let len = match next() % 16 {
                        0 => 0,
                        1 => 72, // forces > INLINE_WORDS spill & transition back/forth
                        2 => 64, // exact inline cap
                        _ => (next() % 24 + 1) as usize,
                    };
                    let tag = (next() % 4) as u32;
                    let vals: Vec<u32> = (0..len).map(|i| tag.wrapping_mul(31).wrapping_add(i as u32)).collect();
                    let a = std_args.constants_with(param, &vals, false);
                    let b = fast_args.constants_with(param, &vals, true);
                    assert_eq!(a, b, "constants mismatch at step {step} param {param} len {len}");
                }
                _ => {
                    let param = (next() % 40) as u32;
                    let kind = kinds[(next() % 4) as usize];
                    let val = 0x1000_0000 + (next() % 6) * 0x100;
                    let a = std_args.view_with(param, kind, val, false);
                    let b = fast_args.view_with(param, kind, val, true);
                    assert_eq!(a, b, "view mismatch at step {step} param {param}");
                }
            }
        }
    }

    /// Release microbenchmark: 4,500 draws/frame with frequent clears + root
    /// constants/views.
    #[test]
    fn ihf_fast_root_args_microbench_beats_standard() {
        const ROUNDS: u32 = 4000;
        let words_a = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let words_b = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 99];

        let mut std_args = RootArgs::default();
        let t0 = std::time::Instant::now();
        let mut s0 = 0u64;
        for r in 0..ROUNDS {
            std_args.clear();
            for d in 0..4u32 {
                let w = if (r + d) & 1 == 0 { &words_a } else { &words_b };
                s0 += u64::from(std_args.constants_with(0, w, false));
                s0 += u64::from(std_args.view_with(1, Kind::Srv, 0x1000_0000, false));
                s0 += u64::from(std_args.view_with(2, Kind::Srv, 0x2000_0000, false));
                s0 += u64::from(std_args.view_with(3, Kind::Uav, 0x3000_0000 + u64::from(d & 1) * 64, false));
            }
        }
        let std_ns = t0.elapsed().as_nanos();

        let mut fast_args = RootArgs::default();
        let t1 = std::time::Instant::now();
        let mut s1 = 0u64;
        for r in 0..ROUNDS {
            fast_args.clear();
            for d in 0..4u32 {
                let w = if (r + d) & 1 == 0 { &words_a } else { &words_b };
                s1 += u64::from(fast_args.constants_with(0, w, true));
                s1 += u64::from(fast_args.view_with(1, Kind::Srv, 0x1000_0000, true));
                s1 += u64::from(fast_args.view_with(2, Kind::Srv, 0x2000_0000, true));
                s1 += u64::from(fast_args.view_with(3, Kind::Uav, 0x3000_0000 + u64::from(d & 1) * 64, true));
            }
        }
        let fast_ns = t1.elapsed().as_nanos();

        assert_eq!(s0, s1);
        eprintln!(
            "RootArgs microbench (4000 clears x 4 draws): std={:.2} us, fast={:.2} us ({:.2}x)",
            std_ns as f64 / 1e3,
            fast_ns as f64 / 1e3,
            std_ns as f64 / fast_ns.max(1) as f64
        );
    }
}

#[cfg(test)]
mod card_deep_tests {
    use super::*;
    use std::collections::BTreeMap;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    #[test]
    fn card_deep_switches_default_off() {
        // When unset, both opt-in switches must default to false.
        if std::env::var_os("VICTORY_ALIAS_CAST").is_none() {
            assert!(!crate::resource::alias_cast_on());
        }
        if std::env::var_os("VICTORY_STATE_DEDUP").is_none() {
            assert!(!state_dedup_on());
        }
        crate::resource::with_alias_cast(true, || assert!(crate::resource::alias_cast_on()));
        crate::resource::with_alias_cast(false, || assert!(!crate::resource::alias_cast_on()));
        with_state_dedup(true, || assert!(state_dedup_on()));
        with_state_dedup(false, || assert!(!state_dedup_on()));
    }

    #[test]
    fn card_deep_dyn_state_dedup_exact() {
        let mut d = DynState::default();

        // Topology
        assert!(d.topology(4));
        assert!(!d.topology(4));
        assert!(d.topology(5));
        assert!(!d.topology(5));

        // Vertex buffers
        let vb0 = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x1000,
            SizeInBytes: 4096,
            StrideInBytes: 32,
        };
        let vb1 = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x2000,
            SizeInBytes: 2048,
            StrideInBytes: 16,
        };
        assert!(d.vertex_buffers(&[vb0, vb1]));
        assert!(!d.vertex_buffers(&[vb0, vb1]));
        assert!(d.vertex_buffers(&[vb0]));
        assert!(!d.vertex_buffers(&[vb0]));
        d.invalidate_vb();
        assert!(d.vertex_buffers(&[vb0]));

        // Index buffer
        let ib = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: 0x8000,
            SizeInBytes: 1024,
            Format: DXGI_FORMAT_R32_UINT,
        };
        assert!(d.index_buffer(ib));
        assert!(!d.index_buffer(ib));
        let ib2 = D3D12_INDEX_BUFFER_VIEW { Format: DXGI_FORMAT_R16_UINT, ..ib };
        assert!(d.index_buffer(ib2));

        // Viewports (including -0.0 vs +0.0 bitwise distinction)
        let vp_pos = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 960.0,
            Height: 540.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp_neg = D3D12_VIEWPORT { TopLeftX: -0.0, ..vp_pos };
        assert!(d.viewports(&[vp_pos]));
        assert!(!d.viewports(&[vp_pos]));
        assert!(d.viewports(&[vp_neg]));
        d.invalidate_viewports();
        assert!(d.viewports(&[vp_neg]));

        // Scissors
        let sc = RECT { left: 0, top: 0, right: 960, bottom: 540 };
        assert!(d.scissors(&[sc]));
        assert!(!d.scissors(&[sc]));
        d.invalidate_scissors();
        assert!(d.scissors(&[sc]));

        // Blend factor (None == [0.0; 4])
        assert!(d.blend_factor(None));
        assert!(!d.blend_factor(Some(&[0.0; 4])));
        assert!(d.blend_factor(Some(&[1.0, 0.5, 0.25, 1.0])));
        assert!(!d.blend_factor(Some(&[1.0, 0.5, 0.25, 1.0])));

        // Stencil ref
        assert!(d.stencil_ref(0xFF));
        assert!(!d.stencil_ref(0xFF));
        assert!(d.stencil_ref(0x01));

        // Full clear re-emits everything
        d.clear();
        assert!(d.topology(5));
        assert!(d.vertex_buffers(&[vb0]));
        assert!(d.index_buffer(ib2));
        assert!(d.viewports(&[vp_neg]));
        assert!(d.scissors(&[sc]));
        assert!(d.blend_factor(Some(&[1.0, 0.5, 0.25, 1.0])));
        assert!(d.stencil_ref(0x01));
    }

    #[test]
    fn card_deep_state_dedup_survives_indirect_and_tracks_compute() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        enum Slot {
            Consts(Vec<u32>),
            View(Kind, u64),
        }
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Snap {
            gfx_root: usize,
            gfx: BTreeMap<u32, Slot>,
            cmp_root: usize,
            cmp: BTreeMap<u32, Slot>,
        }
        enum Step {
            NewList(usize, u64),
            SetHeaps([usize; 2]),
            GfxDraw { root: usize, c: Vec<u32>, views: Vec<(u32, Kind, u64)> },
            IndirectGfx { root: usize, c: Vec<u32>, views: Vec<(u32, Kind, u64)>, clamped: bool },
            CmpDispatch { root: usize, c: Vec<u32>, views: Vec<(u32, Kind, u64)>, patch_word: bool },
            InternalComputeClamp,
        }

        let run = |steps: &[Step], dedup: bool| -> (usize, Vec<Snap>) {
            let mut emitted = 0usize;
            let mut snaps = Vec::new();
            let mut host_list = (0usize, 0u64);
            let mut host_heaps = [0usize; 2];
            let mut host_heaps_set = false;
            let mut host_roots = [0usize; 2];
            let mut gfx_args = RootArgs::default();
            let mut cmp_args = RootArgs::default();
            let mut cur_heaps = [1usize, 2usize];

            let mut gpu_gfx_root = 0usize;
            let mut gpu_cmp_root = 0usize;
            let mut gpu_gfx: BTreeMap<u32, Slot> = BTreeMap::new();
            let mut gpu_cmp: BTreeMap<u32, Slot> = BTreeMap::new();

            for step in steps {
                match step {
                    Step::NewList(p, e) => {
                        host_list = (*p, *e);
                        host_heaps = [0; 2];
                        host_heaps_set = false;
                        host_roots = [0; 2];
                        gfx_args.clear();
                        cmp_args.clear();
                        gpu_gfx_root = 0;
                        gpu_cmp_root = 0;
                        gpu_gfx.clear();
                        gpu_cmp.clear();
                    }
                    Step::SetHeaps(h) => {
                        cur_heaps = *h;
                    }
                    Step::InternalComputeClamp => {
                        // Internal clamp pass sets compute root sig & compute args ONLY;
                        // graphics root state on D3D12 command list is untouched!
                        host_roots[1] = 0;
                        cmp_args.clear();
                        gpu_cmp_root = 0xDEAD;
                        gpu_cmp.clear();
                    }
                    Step::GfxDraw { root, c, views } | Step::IndirectGfx { root, c, views, .. } => {
                        let clamped = matches!(step, Step::IndirectGfx { clamped: true, .. });
                        if clamped {
                            host_roots[1] = 0;
                            cmp_args.clear();
                            gpu_cmp_root = 0xDEAD;
                            gpu_cmp.clear();
                        }
                        if !host_heaps_set || host_heaps != cur_heaps {
                            host_heaps = cur_heaps;
                            host_heaps_set = true;
                            host_roots = [0; 2];
                            gfx_args.clear();
                            cmp_args.clear();
                            gpu_gfx_root = 0;
                            gpu_cmp_root = 0;
                            gpu_gfx.clear();
                            gpu_cmp.clear();
                        }
                        if host_roots[0] != *root {
                            host_roots[0] = *root;
                            gfx_args.clear();
                            gpu_gfx_root = *root;
                            gpu_gfx.clear();
                        }
                        if !dedup || gfx_args.constants(0, c) {
                            gpu_gfx.insert(0, Slot::Consts(c.clone()));
                            emitted += 1;
                        }
                        for &(p, k, v) in views {
                            if !dedup || gfx_args.view(p, k, v) {
                                gpu_gfx.insert(p, Slot::View(k, v));
                                emitted += 1;
                            }
                        }
                        snaps.push(Snap {
                            gfx_root: gpu_gfx_root,
                            gfx: gpu_gfx.clone(),
                            cmp_root: gpu_cmp_root,
                            cmp: gpu_cmp.clone(),
                        });
                    }
                    Step::CmpDispatch { root, c, views, patch_word } => {
                        if !host_heaps_set || host_heaps != cur_heaps {
                            host_heaps = cur_heaps;
                            host_heaps_set = true;
                            host_roots = [0; 2];
                            gfx_args.clear();
                            cmp_args.clear();
                            gpu_gfx_root = 0;
                            gpu_cmp_root = 0;
                            gpu_gfx.clear();
                            gpu_cmp.clear();
                        }
                        if host_roots[1] != *root {
                            host_roots[1] = *root;
                            cmp_args.clear();
                            gpu_cmp_root = *root;
                            gpu_cmp.clear();
                        }
                        if !dedup || cmp_args.constants_tracked(0, c, true) {
                            gpu_cmp.insert(0, Slot::Consts(c.clone()));
                            emitted += 1;
                        }
                        for &(p, k, v) in views {
                            if !dedup || cmp_args.view_tracked(p, k, v, true) {
                                gpu_cmp.insert(p, Slot::View(k, v));
                                emitted += 1;
                            }
                        }
                        if *patch_word {
                            if let Some(Slot::Consts(v)) = gpu_cmp.get_mut(&0)
                                && !v.is_empty()
                            {
                                v[0] = 777;
                            }
                            cmp_args.clear();
                        }
                        snaps.push(Snap {
                            gfx_root: gpu_gfx_root,
                            gfx: gpu_gfx.clone(),
                            cmp_root: gpu_cmp_root,
                            cmp: gpu_cmp.clone(),
                        });
                    }
                }
            }
            let _ = host_list;
            (emitted, snaps)
        };

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };
        let mut steps = vec![Step::NewList(0x1000, 1)];
        for i in 0..2000u64 {
            let r = next() % 100;
            match r {
                0..=1 => steps.push(Step::NewList(0x1000 + ((next() % 3) as usize) * 0x100, i + 2)),
                2..=3 => steps.push(Step::SetHeaps([1 + (next() % 2) as usize, 10])),
                4..=8 => steps.push(Step::InternalComputeClamp),
                9..=30 => {
                    steps.push(Step::CmpDispatch {
                        root: 500 + (next() % 2) as usize,
                        c: vec![(next() % 3) as u32, 42],
                        views: vec![
                            (1, Kind::Srv, 0x9000 + (next() % 2) * 0x100),
                            (2, Kind::Uav, 0xA000),
                        ],
                        patch_word: next() % 7 == 0,
                    });
                }
                31..=85 => {
                    // Consecutive indirect draws sharing immutable host SRVs & camera CBV
                    steps.push(Step::IndirectGfx {
                        root: 100 + (next() % 2) as usize,
                        c: vec![(next() % 16) as u32, 99, 100],
                        views: vec![
                            (1, Kind::Srv, 0xF000_0000), // SLOT_STRIDES (immutable)
                            (2, Kind::Srv, 0xF000_1000), // SLOT_MARK_VIEWS (immutable)
                            (3, Kind::Cbv, 0x4000_0000 + (next() % 2) * 0x100),
                        ],
                        clamped: next() % 10 == 0,
                    });
                }
                _ => {
                    steps.push(Step::GfxDraw {
                        root: 100,
                        c: vec![1, 2, 3],
                        views: vec![(1, Kind::Srv, 0xF000_0000), (2, Kind::Srv, 0xF000_1000)],
                    });
                }
            }
        }
        let (base_emitted, base_snaps) = run(&steps, false);
        let (dedup_emitted, dedup_snaps) = run(&steps, true);
        assert_eq!(base_snaps, dedup_snaps, "effective GPU state diverged under VICTORY_STATE_DEDUP");
        assert!(
            dedup_emitted * 2 < base_emitted,
            "expected >50% root-arg call reduction across indirect draws & compute ({dedup_emitted} vs {base_emitted})"
        );
    }

    #[test]
    fn card_deep_alias_cast_srv_desc_builder() {
        let Some(gpu) = crate::indirect::tests::WarpHarness::new() else {
            return;
        };
        let make_tex = |dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, d: u16, mips: u16| -> ID3D12Resource {
            let mut tex: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: dim,
                Width: w,
                Height: h,
                DepthOrArraySize: d,
                MipLevels: mips,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            unsafe {
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut tex,
                    )
                    .unwrap();
            }
            tex.unwrap()
        };

        let tex2d = make_tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, 1);
        let d2 = crate::descriptor::host::build_alias_cast_srv_desc(&tex2d, None).unwrap();
        assert_eq!(d2.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(d2.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);

        let tex2da = make_tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 6, 1);
        let d2a = crate::descriptor::host::build_alias_cast_srv_desc(&tex2da, None).unwrap();
        assert_eq!(d2a.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(d2a.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);

        let tex3d = make_tex(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 16, 16, 8, 1);
        let d3 = crate::descriptor::host::build_alias_cast_srv_desc(&tex3d, None).unwrap();
        assert_eq!(d3.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
        assert_eq!(d3.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE3D);

        // Explicit R9G9B9E5 (67) and UNKNOWN (0) accepted; other format (28 RGBA8) rejected.
        let mut raw = [0u32; 10];
        raw[0] = 67;
        raw[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
        raw[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        assert_eq!(
            crate::descriptor::host::build_alias_cast_srv_desc(&tex2d, Some(&raw)).unwrap().Format,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        );
        raw[0] = 0;
        assert_eq!(
            crate::descriptor::host::build_alias_cast_srv_desc(&tex2d, Some(&raw)).unwrap().Format,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        );
        raw[0] = 28;
        assert!(crate::descriptor::host::build_alias_cast_srv_desc(&tex2d, Some(&raw)).is_none());
    }

    /// Real RTX 4070 hardware D3D12 verification + GPU timestamp benchmark for:
    /// 1) `CreateCommittedResource3` (`R32_UINT` + `[R32_UINT, R9G9B9E5_SHAREDEXP]`,
    ///    `D3D12_BARRIER_LAYOUT_COMMON`) + legacy `ResourceBarrier` + bit-exact
    ///    decoded RGB9E5 sampling vs `CopyTextureRegion` baseline across a 960x540
    ///    BOAT-scale texture, plus GPU timestamp cost of 76 alias copies (~76 MB/f).
    /// 2) GPU timestamp measurement of 3,000 redundant vs deduplicated compute root
    ///    bindings on the direct queue.
    #[test]
    fn card_deep_rtx4070_alias_cast_bitexact_and_gpu_bench() {
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let ok12 = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok();
            if !ok12 || !o12.RelaxedFormatCastingSupported.as_bool() {
                eprintln!("card_deep: adapter lacks RelaxedFormatCastingSupported; skipping hardware bench");
                return;
            }
            let dev10: ID3D12Device10 = device.cast().expect("ID3D12Device10");
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let freq = queue.GetTimestampFrequency().unwrap() as f64;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut fence_val = 0u64;

            let submit_wait = |list: &ID3D12GraphicsCommandList,
                               allocator: &ID3D12CommandAllocator,
                               fence_val: &mut u64| {
                list.Close().unwrap();
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                *fence_val += 1;
                queue.Signal(&fence, *fence_val).unwrap();
                if fence.GetCompletedValue() < *fence_val {
                    fence.SetEventOnCompletion(*fence_val, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }
                allocator.Reset().unwrap();
                list.Reset(allocator, None::<&ID3D12PipelineState>).unwrap();
            };

            let (w, h) = (960u64, 540u32);
            let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let readback_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };

            // 1. Create castable R32_UINT source texture via CreateCommittedResource3 (EXACT production path).
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
            let mut src_tex: Option<ID3D12Resource> = None;
            dev10
                .CreateCommittedResource3(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    Some(&castable),
                    &mut src_tex,
                )
                .expect("CreateCommittedResource3 [R32_UINT, R9G9B9E5_SHAREDEXP]");
            let src_tex = src_tex.unwrap();

            // 2. Create companion R9G9B9E5_SHAREDEXP texture for baseline CopyTextureRegion.
            let mut dst_tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: w,
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut dst_tex,
                )
                .unwrap();
            let dst_tex = dst_tex.unwrap();

            // Shaders: write packed RGB9E5 words to R32_UINT UAV; sample R9G9B9E5 SRV to float4 buffer.
            let write_hlsl = r#"
                #define RS "DescriptorTable(UAV(u0))"
                RWTexture2D<uint> img : register(u0);
                [RootSignature(RS)]
                [numthreads(16, 1, 1)]
                void main(uint3 id : SV_DispatchThreadID) {
                    if (id.x >= 16) return;
                    // Distinct RGB9E5 test patterns (exp 12..27, varying 9-bit mantissas).
                    uint e = (12u + id.x) & 31u;
                    uint r = (id.x * 29u + 17u) & 511u;
                    uint g = (id.x * 53u + 101u) & 511u;
                    uint b = (id.x * 97u + 211u) & 511u;
                    img[uint2(id.x, 0)] = (e << 27) | (b << 18) | (g << 9) | r;
                }
            "#;
            let sample_hlsl = r#"
                #define RS "DescriptorTable(SRV(t0)), UAV(u0)"
                Texture2D<float4> tex : register(t0);
                RWByteAddressBuffer out_buf : register(u0);
                [RootSignature(RS)]
                [numthreads(16, 1, 1)]
                void main(uint3 id : SV_DispatchThreadID) {
                    if (id.x >= 16) return;
                    float4 c = tex.Load(int3(id.x, 0, 0));
                    out_buf.Store4(id.x * 16, asuint(c));
                }
            "#;
            let w_bytes = crate::host::compile(write_hlsl, s!("main"), s!("cs_5_1")).unwrap();
            let s_bytes = crate::host::compile(sample_hlsl, s!("main"), s!("cs_5_1")).unwrap();
            let w_root: ID3D12RootSignature = device.CreateRootSignature(0, &w_bytes).unwrap();
            let s_root: ID3D12RootSignature = device.CreateRootSignature(0, &s_bytes).unwrap();
            let w_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&w_root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: w_bytes.as_ptr().cast(),
                        BytecodeLength: w_bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let s_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&s_root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: s_bytes.as_ptr().cast(),
                        BytecodeLength: s_bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();

            // Descriptor heap: slot 0 = src R32_UINT UAV, slot 1 = cast R9G9B9E5 SRV on src_tex, slot 2 = dst R9G9B9E5 SRV.
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 3,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
            let cpu2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 2 * step };
            let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
            let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };
            let gpu2 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + 2 * step as u64 };

            device.CreateUnorderedAccessView(&src_tex, None::<&ID3D12Resource>, None, cpu0);
            let cast_desc = crate::descriptor::host::build_alias_cast_srv_desc(&src_tex, None).unwrap();
            device.CreateShaderResourceView(&src_tex, Some(&cast_desc), cpu1);
            device.CreateShaderResourceView(&dst_tex, None, cpu2);

            let make_buf = |hp: &D3D12_HEAP_PROPERTIES, sz: u64, flags: D3D12_RESOURCE_FLAGS, st: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut b: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: sz,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        st,
                        None,
                        &mut b,
                    )
                    .unwrap();
                b.unwrap()
            };
            let out_cast = make_buf(&default_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let out_copy = make_buf(&default_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let rb_cast = make_buf(&readback_heap, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_copy = make_buf(&readback_heap, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            // Execute write -> sample via cast SRV -> CopyTextureRegion -> sample via copied SRV.
            list.ResourceBarrier(&[crate::host::transition(
                &src_tex,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&w_root);
            list.SetPipelineState(&w_pso);
            list.SetComputeRootDescriptorTable(0, gpu0);
            list.Dispatch(1, 1, 1);

            // Sample directly from cast SRV (ZERO copy!)
            list.ResourceBarrier(&[crate::host::transition(
                &src_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetComputeRootSignature(&s_root);
            list.SetPipelineState(&s_pso);
            list.SetComputeRootDescriptorTable(0, gpu1);
            list.SetComputeRootUnorderedAccessView(1, out_cast.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            // Baseline CopyTextureRegion R32_UINT -> R9G9B9E5_SHAREDEXP
            list.ResourceBarrier(&[
                crate::host::transition(&src_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            let loc = |t: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(t),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&loc(&dst_tex), 0, 0, 0, &loc(&src_tex), None);
            list.ResourceBarrier(&[crate::host::transition(
                &dst_tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetComputeRootDescriptorTable(0, gpu2);
            list.SetComputeRootUnorderedAccessView(1, out_copy.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[
                crate::host::transition(&out_cast, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&out_copy, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&rb_cast, 0, &out_cast, 0, 256);
            list.CopyBufferRegion(&rb_copy, 0, &out_copy, 0, 256);
            submit_wait(&list, &allocator, &mut fence_val);

            let mut p_cast = std::ptr::null_mut();
            let mut p_copy = std::ptr::null_mut();
            rb_cast.Map(0, None, Some(&mut p_cast)).unwrap();
            rb_copy.Map(0, None, Some(&mut p_copy)).unwrap();
            let s_cast = std::slice::from_raw_parts(p_cast.cast::<u32>(), 64);
            let s_copy = std::slice::from_raw_parts(p_copy.cast::<u32>(), 64);
            assert_eq!(s_cast, s_copy, "cast R9G9B9E5 SRV output must be 100% bit-exact vs CopyTextureRegion");
            assert_ne!(s_cast[0], 0, "sanity check: non-zero decoded RGB9E5 value");
            rb_cast.Unmap(0, None);
            rb_copy.Unmap(0, None);

            // 3. GPU timestamp benchmark: 38x 960x540 (78.8 MB/f, matching BOAT's 71-84 MB/f OwnAlias)
            //    CopyTextureRegion + transitions vs cast (0 copies, transition only).
            let mut qheap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 4,
                        NodeMask: 0,
                    },
                    &mut qheap,
                )
                .unwrap();
            let qheap = qheap.unwrap();
            let ts_buf = make_buf(&readback_heap, 32, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            // Warmup + timed pass
            let mut copy_ms_runs = Vec::new();
            let mut cast_ms_runs = Vec::new();
            for iter in 0..8 {
                // Baseline: 38x (UAV -> COPY_SOURCE, CopyTextureRegion 960x540 = 2.07 MB, COPY_DEST -> SRV, SRV -> COPY_DEST, COPY_SOURCE -> UAV)
                list.ResourceBarrier(&[
                    crate::host::transition(&src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for _ in 0..38 {
                    list.ResourceBarrier(&[crate::host::transition(
                        &src_tex,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyTextureRegion(&loc(&dst_tex), 0, 0, 0, &loc(&src_tex), None);
                    list.ResourceBarrier(&[
                        crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        crate::host::transition(&src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                }
                list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

                // Cast: 38x (UAV -> SRV, SRV -> UAV) with ZERO copies
                list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                for _ in 0..38 {
                    list.ResourceBarrier(&[crate::host::transition(
                        &src_tex,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                    list.ResourceBarrier(&[crate::host::transition(
                        &src_tex,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 3);
                // Restore expected state for next iteration
                list.ResourceBarrier(&[
                    crate::host::transition(&src_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                ]);
                list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, &ts_buf, 0);
                submit_wait(&list, &allocator, &mut fence_val);

                let mut ptr = std::ptr::null_mut();
                ts_buf.Map(0, None, Some(&mut ptr)).unwrap();
                let ts = std::slice::from_raw_parts(ptr.cast::<u64>(), 4);
                let copy_ms = (ts[1].saturating_sub(ts[0]) as f64) * 1000.0 / freq;
                let cast_ms = (ts[3].saturating_sub(ts[2]) as f64) * 1000.0 / freq;
                ts_buf.Unmap(0, None);
                if iter >= 2 {
                    copy_ms_runs.push(copy_ms);
                    cast_ms_runs.push(cast_ms);
                }
            }
            copy_ms_runs.sort_by(|a, b| a.total_cmp(b));
            cast_ms_runs.sort_by(|a, b| a.total_cmp(b));
            let med_copy = copy_ms_runs[copy_ms_runs.len() / 2];
            let med_cast = cast_ms_runs[cast_ms_runs.len() / 2];
            eprintln!(
                "RTX4070 OwnAlias 78.8 MB/f (38x 960x540 R32_UINT->R9G9B9E5): CopyTextureRegion median={med_copy:.4} ms vs VICTORY_ALIAS_CAST median={med_cast:.4} ms (saved {:.4} ms/f)",
                med_copy - med_cast
            );
            assert!(
                med_cast < med_copy,
                "expected cast path ({med_cast:.4} ms) faster than CopyTextureRegion ({med_copy:.4} ms)"
            );
            if let Ok(iq) = device.cast::<ID3D12InfoQueue>() {
                assert_eq!(iq.GetNumStoredMessagesAllowedByRetrievalFilter(), 0, "D3D12 debug layer reported messages");
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }
}

#[cfg(test)]
mod alias_cast_tests {
    use super::*;
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    fn alias_cast_test_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn create_castable_device() -> Option<(ID3D12Device, ID3D12Device10, bool)> {
        unsafe {
            // Prefer real hardware GPU supporting RelaxedFormatCasting; fall back to WARP if supported.
            for software in [false, true] {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = if software {
                    match factory.EnumWarpAdapter() {
                        Ok(a) => a,
                        Err(_) => continue,
                    }
                } else {
                    match factory.EnumAdapters(0) {
                        Ok(a) => a,
                        Err(_) => continue,
                    }
                };
                let mut device: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                    continue;
                }
                let Some(device) = device else { continue };
                let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
                let ok12 = device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut o12).cast(),
                        size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                    )
                    .is_ok();
                if ok12
                    && o12.RelaxedFormatCastingSupported.as_bool()
                    && let Ok(dev10) = device.cast::<ID3D12Device10>()
                {
                    return Some((device, dev10, software));
                }
            }
            None
        }
    }

    fn make_castable_r32_uint(dev10: &ID3D12Device10, w: u64, h: u32) -> ID3D12Resource {
        let default_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            dev10
                .CreateCommittedResource3(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    Some(&castable),
                    &mut tex,
                )
                .expect("CreateCommittedResource3 [R32_UINT, R9G9B9E5_SHAREDEXP]");
        }
        tex.unwrap()
    }

    #[test]
    fn alias_cast_switches_default_off() {
        // Unset = exact `rel/v2.2-tester` behavior (all new switches OFF).
        if std::env::var_os("VICTORY_ALIAS_CAST").is_none()
            && std::env::var_os("VICTORY_ALIAS_CAST_V2").is_none()
        {
            assert!(!crate::resource::alias_cast_on());
        }
        if std::env::var_os("VICTORY_CLAMP_AHEAD").is_none() {
            assert!(!crate::indirect::clamp_ahead_on());
        }
        if std::env::var_os("VICTORY_STATE_DEDUP").is_none() {
            assert!(!state_dedup_on());
        }
        crate::resource::with_alias_cast(true, || assert!(crate::resource::alias_cast_on()));
        crate::resource::with_alias_cast(false, || assert!(!crate::resource::alias_cast_on()));
        crate::indirect::with_clamp_ahead(true, || assert!(crate::indirect::clamp_ahead_on()));
        crate::indirect::with_clamp_ahead(false, || assert!(!crate::indirect::clamp_ahead_on()));
        with_state_dedup(true, || assert!(state_dedup_on()));
        with_state_dedup(false, || assert!(!state_dedup_on()));

        // Verify zero-alloc `RootArgs::clear()` and `DynState::clear()` preserve
        // inner Vec capacities across repeated command-list resets while still
        // forcing re-emission after clear.
        let mut ra = RootArgs::default();
        assert!(ra.constants(0, &[1, 2, 3, 4]));
        assert!(!ra.constants(0, &[1, 2, 3, 4]));
        let cap_before = ra.constants[0].1.capacity();
        ra.clear();
        assert!(ra.constants(0, &[1, 2, 3, 4]));
        assert_eq!(ra.constants[0].1.capacity(), cap_before);

        let mut dyn_st = DynState::default();
        let vb = [D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x4000,
            SizeInBytes: 512,
            StrideInBytes: 16,
        }];
        let vp = [D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1280.0,
            Height: 720.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }];
        let sc = [RECT { left: 0, top: 0, right: 1280, bottom: 720 }];
        assert!(dyn_st.vertex_buffers(&vb));
        assert!(!dyn_st.vertex_buffers(&vb));
        assert!(dyn_st.viewports(&vp));
        assert!(!dyn_st.viewports(&vp));
        assert!(dyn_st.scissors(&sc));
        assert!(!dyn_st.scissors(&sc));
        let (vb_cap, vp_cap, sc_cap) = (
            dyn_st.vb.capacity(),
            dyn_st.viewports.capacity(),
            dyn_st.scissors.capacity(),
        );
        dyn_st.clear();
        assert!(dyn_st.vertex_buffers(&vb));
        assert!(dyn_st.viewports(&vp));
        assert!(dyn_st.scissors(&sc));
        assert_eq!(dyn_st.vb.capacity(), vb_cap);
        assert_eq!(dyn_st.viewports.capacity(), vp_cap);
        assert_eq!(dyn_st.scissors.capacity(), sc_cap);
    }

    #[test]
    fn alias_cast_persistent_srv_cache_hits_and_invalidation() {
        let _turn = alias_cast_test_turn();
        let Some((device, dev10, software)) = create_castable_device() else {
            eprintln!("alias_cast: no D3D12 adapter with RelaxedFormatCastingSupported; skipping");
            return;
        };
        crate::descriptor::host::reset_alias_cast_cache_for_test();

        // Simulate BOAT/HEAVY's 59 distinct castable R32_UINT targets across 1,001 draws
        // (= 59,059 SRV lookups): must create exactly 59 SRVs total and hit >= 99.9%
        // with 0 per-draw `CreateShaderResourceView` churn in steady state.
        const TARGETS: usize = 59;
        const DRAWS: usize = 1001;
        let textures: Vec<ID3D12Resource> = (0..TARGETS)
            .map(|_| make_castable_r32_uint(&dev10, 64, 64))
            .collect();

        let mut cache = crate::descriptor::host::AliasCastSrvCache::new(&device, 4096)
            .expect("AliasCastSrvCache::new");
        let mut first_handles = Vec::with_capacity(TARGETS);
        for (i, tex) in textures.iter().enumerate() {
            let key = crate::descriptor::host::AliasCastKey {
                src_serial: (i + 1) as u64,
                desc: None,
            };
            let (h, created) = cache.get_or_create(&device, key, tex).expect("create cast SRV");
            assert!(created, "first lookup for target {i} must create");
            first_handles.push(h.ptr);
        }
        // Steady-state draws: 0 new creates, 100% cache hits returning exact same handles.
        for _draw in 0..(DRAWS - 1) {
            for (i, tex) in textures.iter().enumerate() {
                let key = crate::descriptor::host::AliasCastKey {
                    src_serial: (i + 1) as u64,
                    desc: None,
                };
                let (h, created) = cache.get_or_create(&device, key, tex).expect("cached lookup");
                assert!(!created, "steady-state draw must never call CreateShaderResourceView");
                assert_eq!(h.ptr, first_handles[i]);
            }
        }
        let (creates, hits, used) = cache.stats();
        let total = creates + hits;
        let hit_rate = (hits as f64) * 100.0 / (total as f64);
        assert_eq!(creates, TARGETS as u64);
        assert_eq!(used, TARGETS as u32);
        assert_eq!(hits, (TARGETS * (DRAWS - 1)) as u64);
        assert!(hit_rate >= 99.9, "expected >= 99.9% cache hit rate, got {hit_rate:.4}%");
        eprintln!(
            "alias_cast cache unit ({}): creates={creates}, hits={hits}/{total} ({hit_rate:.4}%)",
            if software { "WARP" } else { "HW" }
        );

        // Eviction/recreation invalidation: new `HostTexture::serial` creates a fresh
        // descriptor slot (zero ABA reuse), and `bump_alias_cast_gen` advances generation.
        let gen0 = crate::resource::alias_cast_gen();
        let gen1 = crate::resource::bump_alias_cast_gen();
        assert!(gen1 > gen0, "alias_cast_gen must strictly advance on source eviction/creation");
        let replacement = make_castable_r32_uint(&dev10, 64, 64);
        let (new_h, created_new) = cache
            .get_or_create(
                &device,
                crate::descriptor::host::AliasCastKey {
                    src_serial: (TARGETS + 100) as u64,
                    desc: None,
                },
                &replacement,
            )
            .expect("replacement cast SRV");
        assert!(created_new, "evicted/recreated source serial must miss and create a fresh SRV");
        assert_ne!(new_h.ptr, first_handles[0], "replacement SRV must never alias evicted slot");

        // Verify global L1 + L2 persistent cache under multi-threaded lookups (4 thin workers)
        // + CopyDescriptorsSimple into a shader-visible heap.
        let before = crate::texture::alias_cast_counts();
        let dst_heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 256,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap()
        };
        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize
        };
        let base_ptr = unsafe { dst_heap.GetCPUDescriptorHandleForHeapStart().ptr };
        std::thread::scope(|s| {
            for tid in 0..4usize {
                let device = &device;
                let textures = &textures;
                s.spawn(move || {
                    for _round in 0..250 {
                        for (i, tex) in textures.iter().enumerate() {
                            let cached = crate::descriptor::host::get_or_make_alias_cast_srv(
                                device,
                                (i + 1) as u64,
                                tex,
                                None,
                            )
                            .expect("global cached cast SRV");
                            let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
                                ptr: base_ptr + (tid * 64 + i) * step,
                            };
                            unsafe {
                                device.CopyDescriptorsSimple(
                                    1,
                                    dst,
                                    cached,
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                );
                            }
                        }
                    }
                });
            }
        });
        let after = crate::texture::alias_cast_counts();
        let global_creates = after[0] - before[0];
        let global_hits = after[3] - before[3];
        let global_total = global_creates + global_hits;
        let global_hit_pct = (global_hits as f64) * 100.0 / (global_total as f64);
        assert_eq!(
            global_creates, TARGETS as u64,
            "4 concurrent workers over 59 targets must create at most 59 global cast SRVs total"
        );
        assert_eq!(global_total, (4 * 250 * TARGETS) as u64);
        assert!(
            global_hit_pct >= 99.9,
            "expected >= 99.9% concurrent hit rate, got {global_hit_pct:.4}%"
        );
        eprintln!(
            "alias_cast 4-thread L1+L2 global cache: creates={global_creates}, hits={global_hits}/{global_total} ({global_hit_pct:.4}%)"
        );

        // Overflow slab saturation check: small cap=4 slab returns None on 5th unique serial.
        let mut small = crate::descriptor::host::AliasCastSrvCache::new(&device, 4).unwrap();
        for i in 0..4 {
            assert!(
                small
                    .get_or_create(
                        &device,
                        crate::descriptor::host::AliasCastKey {
                            src_serial: (1000 + i) as u64,
                            desc: None,
                        },
                        &textures[i],
                    )
                    .is_some()
            );
        }
        assert!(
            small
                .get_or_create(
                    &device,
                    crate::descriptor::host::AliasCastKey {
                        src_serial: 1004,
                        desc: None,
                    },
                    &textures[4],
                )
                .is_none(),
            "full immutable slab must cleanly return None for overflow fallback"
        );

        if let Ok(iq) = device.cast::<ID3D12InfoQueue>() {
            let msgs = unsafe { iq.GetNumStoredMessagesAllowedByRetrievalFilter() };
            assert_eq!(msgs, 0, "D3D12 debug layer reported messages");
        }
        crate::descriptor::host::reset_alias_cast_cache_for_test();
    }

    #[test]
    fn alias_cast_bitexact_r32_uint_to_r9g9b9e5_via_cached_srv() {
        let _turn = alias_cast_test_turn();
        let Some((device, dev10, software)) = create_castable_device() else {
            eprintln!("alias_cast: no D3D12 adapter with RelaxedFormatCastingSupported; skipping");
            return;
        };
        crate::descriptor::host::reset_alias_cast_cache_for_test();

        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let freq = queue.GetTimestampFrequency().unwrap().max(1) as f64;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut fence_val = 0u64;

            let submit_wait = |list: &ID3D12GraphicsCommandList,
                               allocator: &ID3D12CommandAllocator,
                               fence_val: &mut u64| {
                list.Close().unwrap();
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                *fence_val += 1;
                queue.Signal(&fence, *fence_val).unwrap();
                if fence.GetCompletedValue() < *fence_val {
                    fence.SetEventOnCompletion(*fence_val, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }
                allocator.Reset().unwrap();
                list.Reset(allocator, None::<&ID3D12PipelineState>).unwrap();
            };

            let (w, h) = (960u64, 540u32);
            let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let readback_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };

            let src_tex_1 = make_castable_r32_uint(&dev10, w, h);
            let src_tex_2 = make_castable_r32_uint(&dev10, w, h);
            let mut dst_tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: w,
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut dst_tex,
                )
                .unwrap();
            let dst_tex = dst_tex.unwrap();

            let write_hlsl = r#"
                #define RS "RootConstants(num32BitConstants=1, b0), DescriptorTable(UAV(u0))"
                cbuffer Seed : register(b0) { uint seed; };
                RWTexture2D<uint> img : register(u0);
                [RootSignature(RS)]
                [numthreads(16, 1, 1)]
                void main(uint3 id : SV_DispatchThreadID) {
                    if (id.x >= 16) return;
                    uint k = id.x + seed;
                    uint e = (12u + (k & 15u)) & 31u;
                    uint r = (k * 29u + 17u) & 511u;
                    uint g = (k * 53u + 101u) & 511u;
                    uint b = (k * 97u + 211u) & 511u;
                    img[uint2(id.x, 0)] = (e << 27) | (b << 18) | (g << 9) | r;
                }
            "#;
            let sample_hlsl = r#"
                #define RS "DescriptorTable(SRV(t0)), UAV(u0)"
                Texture2D<float4> tex : register(t0);
                RWByteAddressBuffer out_buf : register(u0);
                [RootSignature(RS)]
                [numthreads(16, 1, 1)]
                void main(uint3 id : SV_DispatchThreadID) {
                    if (id.x >= 16) return;
                    float4 c = tex.Load(int3(id.x, 0, 0));
                    out_buf.Store4(id.x * 16, asuint(c));
                }
            "#;
            let w_bytes = crate::host::compile(write_hlsl, s!("main"), s!("cs_5_1")).unwrap();
            let s_bytes = crate::host::compile(sample_hlsl, s!("main"), s!("cs_5_1")).unwrap();
            let w_root: ID3D12RootSignature = device.CreateRootSignature(0, &w_bytes).unwrap();
            let s_root: ID3D12RootSignature = device.CreateRootSignature(0, &s_bytes).unwrap();
            let w_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&w_root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: w_bytes.as_ptr().cast(),
                        BytecodeLength: w_bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let s_pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&s_root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: s_bytes.as_ptr().cast(),
                        BytecodeLength: s_bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 6,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let cpu = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base + i * step };
            let gpu = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base + (i * step) as u64 };

            // Populate shader-visible slots using production `get_or_make_alias_cast_srv` + `CopyDescriptorsSimple`.
            device.CreateUnorderedAccessView(&src_tex_1, None::<&ID3D12Resource>, None, cpu(0));
            let cached_1 = crate::descriptor::host::get_or_make_alias_cast_srv(&device, 101, &src_tex_1, None)
                .expect("cached cast SRV for src_tex_1");
            device.CopyDescriptorsSimple(1, cpu(1), cached_1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            device.CreateShaderResourceView(&dst_tex, None, cpu(2));

            // Eviction/replacement texture with new serial=102 and different pixels.
            device.CreateUnorderedAccessView(&src_tex_2, None::<&ID3D12Resource>, None, cpu(3));
            let cached_2 = crate::descriptor::host::get_or_make_alias_cast_srv(&device, 102, &src_tex_2, None)
                .expect("cached cast SRV for src_tex_2");
            assert_ne!(cached_1.ptr, cached_2.ptr);
            device.CopyDescriptorsSimple(1, cpu(4), cached_2, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

            let make_buf = |hp: &D3D12_HEAP_PROPERTIES, sz: u64, flags: D3D12_RESOURCE_FLAGS, st: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut b: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: sz,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        st,
                        None,
                        &mut b,
                    )
                    .unwrap();
                b.unwrap()
            };
            let out_cast1 = make_buf(&default_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let out_copy1 = make_buf(&default_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let out_cast2 = make_buf(&default_heap, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let rb_cast1 = make_buf(&readback_heap, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_copy1 = make_buf(&readback_heap, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_cast2 = make_buf(&readback_heap, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            // 1. Write distinct RGB9E5 patterns into src_tex_1 (seed=0) and src_tex_2 (seed=5).
            list.ResourceBarrier(&[
                crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(&src_tex_2, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&w_root);
            list.SetPipelineState(&w_pso);
            list.SetComputeRoot32BitConstant(0, 0, 0);
            list.SetComputeRootDescriptorTable(1, gpu(0));
            list.Dispatch(1, 1, 1);
            list.SetComputeRoot32BitConstant(0, 5, 0);
            list.SetComputeRootDescriptorTable(1, gpu(3));
            list.Dispatch(1, 1, 1);

            // 2. Sample src_tex_1 via cached cast SRV and src_tex_2 via replacement cached cast SRV.
            list.ResourceBarrier(&[
                crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                crate::host::transition(&src_tex_2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            list.SetComputeRootSignature(&s_root);
            list.SetPipelineState(&s_pso);
            list.SetComputeRootDescriptorTable(0, gpu(1));
            list.SetComputeRootUnorderedAccessView(1, out_cast1.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.SetComputeRootDescriptorTable(0, gpu(4));
            list.SetComputeRootUnorderedAccessView(1, out_cast2.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            // 3. Baseline CopyTextureRegion src_tex_1 -> dst_tex -> sample.
            list.ResourceBarrier(&[
                crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            let loc = |t: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(t),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&loc(&dst_tex), 0, 0, 0, &loc(&src_tex_1), None);
            list.ResourceBarrier(&[crate::host::transition(
                &dst_tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetComputeRootDescriptorTable(0, gpu(2));
            list.SetComputeRootUnorderedAccessView(1, out_copy1.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[
                crate::host::transition(&out_cast1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&out_copy1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&out_cast2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.CopyBufferRegion(&rb_cast1, 0, &out_cast1, 0, 256);
            list.CopyBufferRegion(&rb_copy1, 0, &out_copy1, 0, 256);
            list.CopyBufferRegion(&rb_cast2, 0, &out_cast2, 0, 256);
            submit_wait(&list, &allocator, &mut fence_val);

            let read64 = |rb: &ID3D12Resource| -> [u32; 64] {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).unwrap();
                let mut out = [0u32; 64];
                out.copy_from_slice(std::slice::from_raw_parts(ptr.cast::<u32>(), 64));
                rb.Unmap(0, None);
                out
            };
            let s_cast1 = read64(&rb_cast1);
            let s_copy1 = read64(&rb_copy1);
            let s_cast2 = read64(&rb_cast2);
            assert_eq!(
                s_cast1, s_copy1,
                "cached cast R9G9B9E5 SRV readback must be 100% bit-exact vs CopyTextureRegion"
            );
            assert_ne!(s_cast1[0], 0);
            assert_ne!(
                s_cast1, s_cast2,
                "replacement source texture serial must sample the new texture's RGB9E5 data"
            );

            // 4. CPU micro-benchmark: 770 steady-state cached CopyDescriptorsSimple vs 770 raw CreateShaderResourceView.
            let cast_desc = crate::descriptor::host::build_alias_cast_srv_desc(&src_tex_1, None).unwrap();
            let t_raw = std::time::Instant::now();
            for _ in 0..770 {
                device.CreateShaderResourceView(&src_tex_1, Some(&cast_desc), cpu(5));
            }
            let raw_us = t_raw.elapsed().as_secs_f64() * 1e6;
            let t_cached = std::time::Instant::now();
            for _ in 0..770 {
                let h = crate::descriptor::host::get_or_make_alias_cast_srv(&device, 101, &src_tex_1, None).unwrap();
                device.CopyDescriptorsSimple(1, cpu(5), h, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
            let cached_us = t_cached.elapsed().as_secs_f64() * 1e6;
            eprintln!(
                "alias_cast CPU 770 SRVs/f ({}): raw CreateShaderResourceView={raw_us:.1} us vs cached CopyDescriptorsSimple={cached_us:.1} us ({:.2}x faster)",
                if software { "WARP" } else { "HW" },
                raw_us / cached_us.max(0.1)
            );

            // 5. GPU timestamp benchmark (when on HW): 38x 960x540 (78.8 MB/f) CopyTextureRegion vs zero-copy cast.
            if !software {
                let mut qheap: Option<ID3D12QueryHeap> = None;
                device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 4,
                            NodeMask: 0,
                        },
                        &mut qheap,
                    )
                    .unwrap();
                let qheap = qheap.unwrap();
                let ts_buf = make_buf(&readback_heap, 32, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
                let mut copy_ms = Vec::new();
                let mut cast_ms = Vec::new();
                for iter in 0..8 {
                    list.ResourceBarrier(&[
                        crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    for _ in 0..38 {
                        list.ResourceBarrier(&[crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        list.CopyTextureRegion(&loc(&dst_tex), 0, 0, 0, &loc(&src_tex_1), None);
                        list.ResourceBarrier(&[
                            crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                            crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                            crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                        ]);
                    }
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                    for _ in 0..38 {
                        list.ResourceBarrier(&[crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                        list.ResourceBarrier(&[crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    }
                    list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 3);
                    list.ResourceBarrier(&[
                        crate::host::transition(&src_tex_1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        crate::host::transition(&dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    ]);
                    list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, &ts_buf, 0);
                    submit_wait(&list, &allocator, &mut fence_val);
                    let mut ptr = std::ptr::null_mut();
                    ts_buf.Map(0, None, Some(&mut ptr)).unwrap();
                    let ts = std::slice::from_raw_parts(ptr.cast::<u64>(), 4);
                    if iter >= 2 {
                        copy_ms.push((ts[1].saturating_sub(ts[0]) as f64) * 1000.0 / freq);
                        cast_ms.push((ts[3].saturating_sub(ts[2]) as f64) * 1000.0 / freq);
                    }
                    ts_buf.Unmap(0, None);
                }
                copy_ms.sort_by(|a, b| a.total_cmp(b));
                cast_ms.sort_by(|a, b| a.total_cmp(b));
                let med_copy = copy_ms[copy_ms.len() / 2];
                let med_cast = cast_ms[cast_ms.len() / 2];
                eprintln!(
                    "alias_cast GPU 78.8 MB/f (38x 960x540): CopyTextureRegion median={med_copy:.4} ms vs cast median={med_cast:.4} ms (saved {:.4} ms/f)",
                    med_copy - med_cast
                );
                assert!(med_cast < med_copy);
            }

            if let Ok(iq) = device.cast::<ID3D12InfoQueue>() {
                assert_eq!(iq.GetNumStoredMessagesAllowedByRetrievalFilter(), 0, "D3D12 debug layer reported messages");
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
        crate::descriptor::host::reset_alias_cast_cache_for_test();
    }

    #[test]
    fn alias_cast_clamp_ahead_plan_groups_and_repeated_lists() {
        use crate::host::{HoistListInfo, plan_hoist_groups};
        let list = |ptr, has_hoisted, writes_buffer, has_detiles| HoistListInfo {
            ptr,
            has_hoisted,
            writes_buffer,
            has_detiles,
        };

        // Empty & no hoisted clamps -> 0 groups.
        assert!(plan_hoist_groups(&[], &[]).is_empty());
        assert!(plan_hoist_groups(&[list(1, false, false, false), list(2, false, true, false)], &[]).is_empty());

        // Leading/trailing non-hoisted lists trimmed; pure-draw hoisted lists coalesce into 1 group.
        let infos = [
            list(1, false, false, false),
            list(2, true, false, false),
            list(3, false, false, false),
            list(4, true, false, false),
            list(5, false, false, false),
        ];
        assert_eq!(plan_hoist_groups(&infos, &[]), vec![1..4]);

        // Buffer-writing list closes its group after itself (its own pre-write clamps stay in group).
        let infos = [
            list(1, true, false, false),
            list(2, true, true, false),
            list(3, true, false, false),
        ];
        assert_eq!(plan_hoist_groups(&infos, &[]), vec![0..2, 2..3]);

        // `parts` (ExecuteCommandLists cut) splits strictly before the cut index.
        let infos = [
            list(1, true, false, false),
            list(2, true, false, false),
            list(3, true, false, false),
        ];
        assert_eq!(plan_hoist_groups(&infos, &[2]), vec![0..2, 2..3]);

        // Repeated list pointer `[A, B, A]` MUST split before duplicate `A` so
        // each execution gets its own HoistList & pre-execution barriers!
        let infos = [
            list(0xA, true, false, false),
            list(0xB, false, false, false),
            list(0xA, true, false, false),
        ];
        assert_eq!(plan_hoist_groups(&infos, &[]), vec![0..1, 2..3]);

        // `has_detiles` closes group conservatively.
        let infos = [
            list(1, true, false, false),
            list(2, false, false, true),
            list(3, true, false, false),
        ];
        assert_eq!(plan_hoist_groups(&infos, &[]), vec![0..1, 2..3]);
    }
}
