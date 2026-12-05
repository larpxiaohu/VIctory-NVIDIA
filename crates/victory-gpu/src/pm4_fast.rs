//! `VICTORY_PM4_FAST=1` (strictly OFF when unset): zero-alloc per-draw command
//! state tracking, `u64` dirty-bitmask register banks, direct-indexed root
//! arguments, vertex/index/fixed-function state deduplication, and lock-free
//! per-thread placed-texture caching.
//!
//! When unset, every call path runs the exact `rel/v2.2-tester` baseline code.

use std::sync::OnceLock;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
};

use crate::root_args::Kind;

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Whether `VICTORY_PM4_FAST=1` is enabled (read once; strictly `false` when unset).
#[inline]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    match TEST_OVERRIDE.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = parse_env(std::env::var_os("VICTORY_PM4_FAST").as_deref());
        if enabled {
            tracing::info!(
                "VICTORY_PM4_FAST=1: dirty-bitmask register banks, direct-indexed root args, \
                 precomputed pipeline masks, and zero-alloc draw/lookup caches enabled"
            );
        }
        enabled
    })
}

#[inline]
fn parse_env(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
}

/// Temporarily overrides `pm4_fast::on()` on the current thread inside unit tests.
#[cfg(test)]
pub(crate) struct TestGuard {
    prev: u8,
}

#[cfg(test)]
impl TestGuard {
    pub(crate) fn set(enabled: bool) -> Self {
        let prev = TEST_OVERRIDE.replace(if enabled { 2 } else { 1 });
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        TEST_OVERRIDE.set(self.prev);
    }
}

// =============================================================================
// 1. Inline Zero-Alloc Root Register File + u64 Dirty Bitmasks
// =============================================================================

pub(crate) const KIND_NONE: u8 = 0;
pub(crate) const KIND_TABLE: u8 = 1;
pub(crate) const KIND_VIEW: u8 = 2;
pub(crate) const KIND_CONST: u8 = 3;

const INLINE_ROOT_SLOTS: usize = 64;
const INLINE_CONST_BANKS: usize = 8;
const INLINE_CONST_DWORDS: usize = 64;

/// Overflow entry for rare root slots `>= 64`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum OverflowRoot {
    #[default]
    None,
    Table(u64),
    View(u64),
    Constants(Vec<u32>),
}

/// Per-stage (graphics or compute) inline root-argument register file with
/// `u64` dirty bitmasks for constants, tables, and root views.
///
/// Reused across `State::reset()` without freeing heap capacity.
pub(crate) struct FastRootBank {
    /// Active kind per slot `0..64` (`KIND_*`).
    kinds: [u8; INLINE_ROOT_SLOTS],
    /// For `KIND_TABLE` / `KIND_VIEW`: the 64-bit handle or GPU address.
    /// For `KIND_CONST`: low 16 bits = pool index (`0..8` inline, `8..` overflow),
    /// high 32 bits = current length in dwords.
    values: [u64; INLINE_ROOT_SLOTS],
    /// Inline constant storage for up to 8 constant root slots of up to 64 dwords each.
    const_dwords: [[u32; INLINE_CONST_DWORDS]; INLINE_CONST_BANKS],
    /// Number of inline constant banks claimed since the last reset.
    const_used: u8,
    /// Overflow constant vectors (used only if >8 constant slots or >64 dwords in one slot).
    overflow_consts: Vec<Vec<u32>>,
    /// Rare root slots `>= 64`.
    overflow_slots: Vec<OverflowRoot>,
    /// Slots `0..64` whose `Constants` binding changed (or switched to/from `Constants`).
    pub(crate) dirty_consts: u64,
    /// Slots `0..64` whose `Table` binding changed (or switched to/from `Table`).
    pub(crate) dirty_tables: u64,
    /// Slots `0..64` whose `View` binding changed (or switched to/from `View`).
    pub(crate) dirty_views: u64,
    /// Whether any slot `>= 64` changed.
    pub(crate) dirty_high: bool,
}

impl Default for FastRootBank {
    fn default() -> Self {
        Self {
            kinds: [KIND_NONE; INLINE_ROOT_SLOTS],
            values: [0; INLINE_ROOT_SLOTS],
            const_dwords: [[0; INLINE_CONST_DWORDS]; INLINE_CONST_BANKS],
            const_used: 0,
            overflow_consts: Vec::new(),
            overflow_slots: Vec::new(),
            dirty_consts: u64::MAX,
            dirty_tables: u64::MAX,
            dirty_views: u64::MAX,
            dirty_high: true,
        }
    }
}

impl FastRootBank {
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.kinds = [KIND_NONE; INLINE_ROOT_SLOTS];
        self.const_used = 0;
        for v in &mut self.overflow_consts {
            v.clear();
        }
        self.overflow_consts.clear();
        self.overflow_slots.clear();
        self.dirty_consts = u64::MAX;
        self.dirty_tables = u64::MAX;
        self.dirty_views = u64::MAX;
        self.dirty_high = true;
    }

    #[inline]
    fn mark_old_kind_dirty(&mut self, old_kind: u8, bit: u64) {
        match old_kind {
            KIND_CONST => self.dirty_consts |= bit,
            KIND_TABLE => self.dirty_tables |= bit,
            KIND_VIEW => self.dirty_views |= bit,
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn set_table(&mut self, slot: u32, handle: u64) -> bool {
        let s = slot as usize;
        if s < INLINE_ROOT_SLOTS {
            let old = self.kinds[s];
            if old == KIND_TABLE && self.values[s] == handle {
                return false;
            }
            let bit = 1u64 << s;
            if old != KIND_TABLE {
                self.mark_old_kind_dirty(old, bit);
            }
            self.kinds[s] = KIND_TABLE;
            self.values[s] = handle;
            self.dirty_tables |= bit;
            return true;
        }
        self.set_overflow(s - INLINE_ROOT_SLOTS, OverflowRoot::Table(handle))
    }

    #[inline]
    pub(crate) fn set_view(&mut self, slot: u32, address: u64) -> bool {
        let s = slot as usize;
        if s < INLINE_ROOT_SLOTS {
            let old = self.kinds[s];
            if old == KIND_VIEW && self.values[s] == address {
                return false;
            }
            let bit = 1u64 << s;
            if old != KIND_VIEW {
                self.mark_old_kind_dirty(old, bit);
            }
            self.kinds[s] = KIND_VIEW;
            self.values[s] = address;
            self.dirty_views |= bit;
            return true;
        }
        self.set_overflow(s - INLINE_ROOT_SLOTS, OverflowRoot::View(address))
    }

    /// Fast specialized single-dword constant write (matches `Set*Root32BitConstant`).
    #[inline]
    pub(crate) fn set_constant_one(&mut self, slot: u32, value: u32, offset: u32) -> bool {
        let s = slot as usize;
        let off = offset as usize;
        if s < INLINE_ROOT_SLOTS && off < INLINE_CONST_DWORDS {
            let old = self.kinds[s];
            if old == KIND_CONST {
                let packed = self.values[s];
                let idx = (packed & 0xffff) as usize;
                let len = (packed >> 32) as usize;
                if idx < INLINE_CONST_BANKS {
                    let bank = &mut self.const_dwords[idx];
                    if off < len {
                        if bank[off] == value {
                            return false;
                        }
                        bank[off] = value;
                    } else {
                        bank[len..off].fill(0);
                        bank[off] = value;
                        self.values[s] = (idx as u64) | (((off + 1) as u64) << 32);
                    }
                    self.dirty_consts |= 1u64 << s;
                    return true;
                }
            } else if usize::from(self.const_used) < INLINE_CONST_BANKS {
                let idx = usize::from(self.const_used);
                self.const_used += 1;
                let bank = &mut self.const_dwords[idx];
                bank[..off].fill(0);
                bank[off] = value;
                let bit = 1u64 << s;
                self.mark_old_kind_dirty(old, bit);
                self.kinds[s] = KIND_CONST;
                self.values[s] = (idx as u64) | (((off + 1) as u64) << 32);
                self.dirty_consts |= bit;
                return true;
            }
        }
        self.set_constants(slot, &[value], offset)
    }

    /// Batch constant register-range write via `copy_from_slice` (matches
    /// `Set*Root32BitConstants` bit-identically, including empty writes and gaps).
    #[inline]
    pub(crate) fn set_constants(&mut self, slot: u32, values: &[u32], offset: u32) -> bool {
        let s = slot as usize;
        let off = offset as usize;
        let end = off + values.len();
        if s < INLINE_ROOT_SLOTS {
            let bit = 1u64 << s;
            let old = self.kinds[s];
            if old == KIND_CONST {
                let packed = self.values[s];
                let idx = (packed & 0xffff) as usize;
                let len = (packed >> 32) as usize;
                if idx < INLINE_CONST_BANKS {
                    if end <= INLINE_CONST_DWORDS {
                        let bank = &mut self.const_dwords[idx];
                        let changed = if end > len {
                            if off > len {
                                bank[len..off].fill(0);
                            }
                            bank[off..end].copy_from_slice(values);
                            self.values[s] = (idx as u64) | ((end as u64) << 32);
                            true
                        } else if bank[off..end] != *values {
                            bank[off..end].copy_from_slice(values);
                            true
                        } else {
                            false
                        };
                        if changed {
                            self.dirty_consts |= bit;
                        }
                        return changed;
                    }
                    // Spill existing inline bank to overflow_consts.
                    let mut spilled = Vec::with_capacity(end);
                    spilled.extend_from_slice(&self.const_dwords[idx][..len]);
                    spilled.resize(end, 0);
                    spilled[off..end].copy_from_slice(values);
                    let ov_idx = INLINE_CONST_BANKS + self.overflow_consts.len();
                    self.overflow_consts.push(spilled);
                    self.values[s] = (ov_idx as u64) | ((end as u64) << 32);
                    self.dirty_consts |= bit;
                    return true;
                }
                let ov = &mut self.overflow_consts[idx - INLINE_CONST_BANKS];
                let mut changed = false;
                if ov.len() < end {
                    ov.resize(end, 0);
                    changed = true;
                }
                if ov[off..end] != *values {
                    ov[off..end].copy_from_slice(values);
                    changed = true;
                }
                self.values[s] = (idx as u64) | ((ov.len() as u64) << 32);
                if changed {
                    self.dirty_consts |= bit;
                }
                return changed;
            }
            // Newly becoming `KIND_CONST`: always `changed = true` (matches legacy `Root::None != Root::Constants(...)`).
            self.mark_old_kind_dirty(old, bit);
            self.kinds[s] = KIND_CONST;
            self.dirty_consts |= bit;
            if end <= INLINE_CONST_DWORDS && usize::from(self.const_used) < INLINE_CONST_BANKS {
                let idx = usize::from(self.const_used);
                self.const_used += 1;
                let bank = &mut self.const_dwords[idx];
                if off > 0 {
                    bank[..off].fill(0);
                }
                bank[off..end].copy_from_slice(values);
                self.values[s] = (idx as u64) | ((end as u64) << 32);
            } else {
                let mut vec = vec![0u32; end];
                vec[off..end].copy_from_slice(values);
                let ov_idx = INLINE_CONST_BANKS + self.overflow_consts.len();
                self.overflow_consts.push(vec);
                self.values[s] = (ov_idx as u64) | ((end as u64) << 32);
            }
            return true;
        }
        self.set_overflow_constants(s - INLINE_ROOT_SLOTS, values, offset)
    }

    fn set_overflow(&mut self, idx: usize, root: OverflowRoot) -> bool {
        if self.overflow_slots.len() <= idx {
            self.overflow_slots.resize(idx + 1, OverflowRoot::None);
        }
        let changed = self.overflow_slots[idx] != root;
        self.overflow_slots[idx] = root;
        if changed {
            self.dirty_high = true;
        }
        changed
    }

    fn set_overflow_constants(&mut self, idx: usize, values: &[u32], offset: u32) -> bool {
        if self.overflow_slots.len() <= idx {
            self.overflow_slots.resize(idx + 1, OverflowRoot::None);
        }
        let mut changed = false;
        if !matches!(self.overflow_slots[idx], OverflowRoot::Constants(_)) {
            self.overflow_slots[idx] = OverflowRoot::Constants(Vec::new());
            changed = true;
        }
        if let OverflowRoot::Constants(c) = &mut self.overflow_slots[idx] {
            let off = offset as usize;
            let end = off + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            if c[off..end] != *values {
                c[off..end].copy_from_slice(values);
                changed = true;
            }
        }
        if changed {
            self.dirty_high = true;
        }
        changed
    }

    #[inline]
    pub(crate) fn table(&self, slot: u8) -> Option<u64> {
        let s = usize::from(slot);
        if s < INLINE_ROOT_SLOTS {
            (self.kinds[s] == KIND_TABLE).then_some(self.values[s])
        } else {
            match self.overflow_slots.get(s - INLINE_ROOT_SLOTS) {
                Some(&OverflowRoot::Table(h)) => Some(h),
                _ => None,
            }
        }
    }

    #[inline]
    pub(crate) fn view(&self, slot: u8) -> Option<u64> {
        let s = usize::from(slot);
        if s < INLINE_ROOT_SLOTS {
            (self.kinds[s] == KIND_VIEW).then_some(self.values[s])
        } else {
            match self.overflow_slots.get(s - INLINE_ROOT_SLOTS) {
                Some(&OverflowRoot::View(a)) => Some(a),
                _ => None,
            }
        }
    }

    #[inline]
    pub(crate) fn constants(&self, slot: u8) -> Option<&[u32]> {
        let s = usize::from(slot);
        if s < INLINE_ROOT_SLOTS {
            if self.kinds[s] != KIND_CONST {
                return None;
            }
            let packed = self.values[s];
            let idx = (packed & 0xffff) as usize;
            let len = (packed >> 32) as usize;
            if idx < INLINE_CONST_BANKS {
                Some(&self.const_dwords[idx][..len])
            } else {
                Some(self.overflow_consts[idx - INLINE_CONST_BANKS].as_slice())
            }
        } else {
            match self.overflow_slots.get(s - INLINE_ROOT_SLOTS) {
                Some(OverflowRoot::Constants(c)) => Some(c.as_slice()),
                _ => None,
            }
        }
    }

    #[inline]
    pub(crate) fn const_dword(&self, slot: u8, dword: u32) -> Option<u32> {
        let s = usize::from(slot);
        if s < INLINE_ROOT_SLOTS {
            if self.kinds[s] != KIND_CONST {
                return None;
            }
            let packed = self.values[s];
            let idx = (packed & 0xffff) as usize;
            let len = (packed >> 32) as usize;
            let d = dword as usize;
            if idx < INLINE_CONST_BANKS {
                return Some(if d < len { self.const_dwords[idx][d] } else { 0 });
            }
            return Some(
                self.overflow_consts[idx - INLINE_CONST_BANKS]
                    .get(d)
                    .copied()
                    .unwrap_or(0),
            );
        }
        match self.overflow_slots.get(s - INLINE_ROOT_SLOTS) {
            Some(OverflowRoot::Constants(c)) => Some(c.get(dword as usize).copied().unwrap_or(0)),
            _ => None,
        }
    }
}

/// Borrowed active root entry yielded by [`FastRootBank::for_each_active`].
pub(crate) enum ActiveRoot<'a> {
    View(u64),
    Table(u64),
    Constants(&'a [u32]),
}

impl FastRootBank {
    /// Visits every active root binding in ascending slot order (for `memory_ready`
    /// and diagnostics).
    pub(crate) fn for_each_active(&self, mut f: impl FnMut(usize, ActiveRoot<'_>)) {
        for s in 0..INLINE_ROOT_SLOTS {
            match self.kinds[s] {
                KIND_VIEW => f(s, ActiveRoot::View(self.values[s])),
                KIND_TABLE => f(s, ActiveRoot::Table(self.values[s])),
                KIND_CONST => {
                    let packed = self.values[s];
                    let idx = (packed & 0xffff) as usize;
                    let len = (packed >> 32) as usize;
                    let slice = if idx < INLINE_CONST_BANKS {
                        &self.const_dwords[idx][..len]
                    } else {
                        self.overflow_consts[idx - INLINE_CONST_BANKS].as_slice()
                    };
                    f(s, ActiveRoot::Constants(slice));
                }
                _ => {}
            }
        }
        for (i, ov) in self.overflow_slots.iter().enumerate() {
            let s = INLINE_ROOT_SLOTS + i;
            match ov {
                OverflowRoot::View(a) => f(s, ActiveRoot::View(*a)),
                OverflowRoot::Table(h) => f(s, ActiveRoot::Table(*h)),
                OverflowRoot::Constants(c) => f(s, ActiveRoot::Constants(c)),
                OverflowRoot::None => {}
            }
        }
    }
}

// =============================================================================
// 2. Direct-Indexed Zero-Alloc RootArgs (O(1) Lookup + Generation Clear)
// =============================================================================

const FAST_ARG_PARAMS: usize = 64;
const FAST_CONST_SLOTS: usize = 4;
const COUNTS_FLUSH_THRESHOLD: u32 = 512;

/// Direct-indexed replacement for `crate::root_args::RootArgs` with O(1)
/// bitmask checks, O(1) generation-tagged `clear()`, zero per-draw heap
/// allocations, and batched global telemetry counters.
pub(crate) struct FastRootArgs {
    /// Bitmask of graphics root parameters `0..64` currently held in `views`.
    valid_views: u64,
    /// Bitmask of graphics root parameters `0..64` currently held in `const_bufs`.
    valid_consts: u64,
    /// Direct-indexed held views `(Kind, u64)` for `param < 64`.
    views: [(Kind, u64); FAST_ARG_PARAMS],
    /// Direct-indexed mapping `param < 64` -> `(generation, slot 0..4)`.
    const_param_gen: [u32; FAST_ARG_PARAMS],
    const_param_slot: [u8; FAST_ARG_PARAMS],
    const_gen: u32,
    const_used: u8,
    const_lens: [u8; FAST_CONST_SLOTS],
    const_bufs: [[u32; INLINE_CONST_DWORDS]; FAST_CONST_SLOTS],
    /// Rare fallback for `param >= 64`, `>4` constant params, or `values.len() > 64`.
    overflow_consts: Vec<(u32, Vec<u32>)>,
    overflow_views: Vec<(u32, Kind, u64)>,
    /// Local batched telemetry deltas `[const_asked, const_skipped, view_asked, view_skipped]`.
    local_counts: [u32; 4],
    local_ops: u32,
}

impl Default for FastRootArgs {
    fn default() -> Self {
        Self {
            valid_views: 0,
            valid_consts: 0,
            views: [(Kind::Cbv, 0); FAST_ARG_PARAMS],
            const_param_gen: [0; FAST_ARG_PARAMS],
            const_param_slot: [0; FAST_ARG_PARAMS],
            const_gen: 1,
            const_used: 0,
            const_lens: [0; FAST_CONST_SLOTS],
            const_bufs: [[0; INLINE_CONST_DWORDS]; FAST_CONST_SLOTS],
            overflow_consts: Vec::new(),
            overflow_views: Vec::new(),
            local_counts: [0; 4],
            local_ops: 0,
        }
    }
}

impl Drop for FastRootArgs {
    fn drop(&mut self) {
        self.flush_counts();
    }
}

impl FastRootArgs {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.valid_views = 0;
        self.valid_consts = 0;
        if self.const_used > 0 {
            self.const_used = 0;
            self.const_gen = self.const_gen.wrapping_add(1);
            if self.const_gen == 0 {
                self.const_param_gen = [0; FAST_ARG_PARAMS];
                self.const_gen = 1;
            }
        }
        if !self.overflow_consts.is_empty() {
            self.overflow_consts.clear();
        }
        if !self.overflow_views.is_empty() {
            self.overflow_views.clear();
        }
    }

    #[inline]
    pub(crate) fn flush_counts(&mut self) {
        if self.local_ops != 0 {
            crate::root_args::add_counts([
                u64::from(self.local_counts[0]),
                u64::from(self.local_counts[1]),
                u64::from(self.local_counts[2]),
                u64::from(self.local_counts[3]),
            ]);
            self.local_counts = [0; 4];
            self.local_ops = 0;
        }
    }

    /// Records that a graphics constant parameter was skipped via the dirty-bitmask
    /// fast path without re-gathering its dwords.
    #[inline]
    pub(crate) fn note_constants_skipped(&mut self) {
        self.local_counts[0] += 1;
        self.local_counts[1] += 1;
        self.local_ops += 2;
        if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
            self.flush_counts();
            crate::root_args::report();
        }
    }

    /// Returns the currently held slice for `param` (used only in diagnostics builds
    /// to keep `State::user` identical on dirty-mask skips).
    #[cfg(feature = "diagnostics")]
    #[inline]
    pub(crate) fn held_constants(&self, param: u32) -> Option<&[u32]> {
        let p = param as usize;
        if p < FAST_ARG_PARAMS && (self.valid_consts & (1u64 << p)) != 0 && self.const_param_gen[p] == self.const_gen {
            let slot = usize::from(self.const_param_slot[p]);
            let len = usize::from(self.const_lens[slot]);
            return Some(&self.const_bufs[slot][..len]);
        }
        self.overflow_consts
            .iter()
            .find(|(k, _)| *k == param)
            .map(|(_, v)| v.as_slice())
    }

    /// Whether `param` is currently tracked as holding valid constants in the inline bank.
    #[inline]
    pub(crate) fn has_inline_constants(&self, param: u32, dwords: u32) -> bool {
        let p = param as usize;
        if p >= FAST_ARG_PARAMS || (self.valid_consts & (1u64 << p)) == 0 {
            return false;
        }
        if self.const_param_gen[p] != self.const_gen {
            return false;
        }
        let slot = usize::from(self.const_param_slot[p]);
        u32::from(self.const_lens[slot]) == dwords
    }

    /// Returns `true` if `values` must be emitted to `SetGraphicsRoot32BitConstants`
    /// (differs from held or not yet held), and updates the held snapshot.
    #[inline]
    pub(crate) fn constants(&mut self, param: u32, values: &[u32]) -> bool {
        self.local_counts[0] += 1;
        let p = param as usize;
        if p < FAST_ARG_PARAMS && values.len() <= INLINE_CONST_DWORDS {
            let bit = 1u64 << p;
            if (self.valid_consts & bit) != 0 && self.const_param_gen[p] == self.const_gen {
                let slot = usize::from(self.const_param_slot[p]);
                let len = usize::from(self.const_lens[slot]);
                if len == values.len() && self.const_bufs[slot][..len] == *values {
                    self.local_counts[1] += 1;
                    self.local_ops += 2;
                    if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
                        self.flush_counts();
                        crate::root_args::report();
                    }
                    return false;
                }
                self.const_bufs[slot][..values.len()].copy_from_slice(values);
                self.const_lens[slot] = values.len() as u8;
                self.local_ops += 1;
                if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
                    self.flush_counts();
                    crate::root_args::report();
                }
                return true;
            }
            if usize::from(self.const_used) < FAST_CONST_SLOTS {
                // If this parameter previously lived in `overflow_consts` (e.g., >64 dwords
                // then overwritten by <=64 dwords), drop the stale overflow entry so a
                // subsequent >64-dword write cannot match it.
                if !self.overflow_consts.is_empty() {
                    self.overflow_consts.retain(|(k, _)| *k != param);
                }
                let slot = usize::from(self.const_used);
                self.const_used += 1;
                self.const_param_gen[p] = self.const_gen;
                self.const_param_slot[p] = slot as u8;
                self.const_bufs[slot][..values.len()].copy_from_slice(values);
                self.const_lens[slot] = values.len() as u8;
                self.valid_consts |= bit;
                self.local_ops += 1;
                if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
                    self.flush_counts();
                    crate::root_args::report();
                }
                return true;
            }
        }
        // Fallback path (rare: param >= 64, >4 constant params, or len > 64).
        if p < FAST_ARG_PARAMS && (self.valid_consts & (1u64 << p)) != 0 {
            // Param was previously inline with len <= 64 and now grew > 64: invalidate inline bit.
            self.valid_consts &= !(1u64 << p);
        }
        let emit = match self.overflow_consts.iter_mut().find(|(k, _)| *k == param) {
            Some((_, held)) if held.as_slice() == values => {
                self.local_counts[1] += 1;
                self.local_ops += 2;
                false
            }
            Some((_, held)) => {
                held.clear();
                held.extend_from_slice(values);
                self.local_ops += 1;
                true
            }
            None => {
                self.overflow_consts.push((param, values.to_vec()));
                self.local_ops += 1;
                true
            }
        };
        if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
            self.flush_counts();
            crate::root_args::report();
        }
        emit
    }

    /// Returns `true` if `(kind, value)` must be emitted at `param`, and updates
    /// the held snapshot.
    #[inline]
    pub(crate) fn view(&mut self, param: u32, kind: Kind, value: u64) -> bool {
        self.local_counts[2] += 1;
        let p = param as usize;
        if p < FAST_ARG_PARAMS {
            let bit = 1u64 << p;
            if (self.valid_views & bit) != 0 {
                let cur = self.views[p];
                if cur.0 == kind && cur.1 == value {
                    self.local_counts[3] += 1;
                    self.local_ops += 2;
                    if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
                        self.flush_counts();
                        crate::root_args::report();
                    }
                    return false;
                }
            }
            self.views[p] = (kind, value);
            self.valid_views |= bit;
            self.local_ops += 1;
            if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
                self.flush_counts();
                crate::root_args::report();
            }
            return true;
        }
        let emit = match self.overflow_views.iter_mut().find(|(k, ..)| *k == param) {
            Some((_, k, v)) if *k == kind && *v == value => {
                self.local_counts[3] += 1;
                self.local_ops += 2;
                false
            }
            Some(entry) => {
                *entry = (param, kind, value);
                self.local_ops += 1;
                true
            }
            None => {
                self.overflow_views.push((param, kind, value));
                self.local_ops += 1;
                true
            }
        };
        if self.local_ops >= COUNTS_FLUSH_THRESHOLD {
            self.flush_counts();
            crate::root_args::report();
        }
        emit
    }
}

// =============================================================================
// 3. Per-State Fast Tracking: Dirty Masks, Fixed-Function Dedup, MRU Caches
// =============================================================================

pub(crate) const FF_TOPOLOGY: u8 = 1 << 0;
pub(crate) const FF_VIEWPORTS: u8 = 1 << 1;
pub(crate) const FF_SCISSORS: u8 = 1 << 2;
pub(crate) const FF_BLEND: u8 = 1 << 3;
pub(crate) const FF_STENCIL: u8 = 1 << 4;
pub(crate) const FF_DEPTH_BOUNDS: u8 = 1 << 5;

const FRESH_MRU_LEN: usize = 4;
const ROOT_CBV_CACHE_LEN: usize = 16;
const ROOT_SRV_MRU_LEN: usize = 8;
const BOUND_PSO_CACHE_LEN: usize = 16;
const STAGE_MADE_CAP: usize = 8;

/// Snapshot of a `FreshTable` ready-hit for O(1) MRU bypass of `HashMap::get_mut`.
#[derive(Clone, Copy, Default)]
pub(crate) struct FreshMruEntry {
    pub(crate) key: (u64, u32, u64, bool),
    pub(crate) first: u32,
    pub(crate) epoch: u64,
    pub(crate) plan: usize,
    pub(crate) tested_depth: usize,
    pub(crate) direct_len: u32,
    pub(crate) stores: bool,
    pub(crate) marked: bool,
    pub(crate) depth: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RootCbvCacheEntry {
    pub(crate) address: u64,
    pub(crate) gpu: u64,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RootSrvMruEntry {
    pub(crate) heap: usize,
    pub(crate) addr_key: u64,
    pub(crate) slot_index: u32,
}

/// Complete per-`State` fast-path storage allocated lazily once per `List` only
/// when `VICTORY_PM4_FAST=1`. Reused across `State::reset()` with zero frees.
pub(crate) struct FastDrawState {
    pub(crate) gfx: FastRootBank,
    pub(crate) cmp: FastRootBank,
    pub(crate) root_args: FastRootArgs,

    /// Last completed graphics PSO raw pointer (for dirty-mask `user_data` skip).
    pub(crate) last_gfx_pso: usize,
    pub(crate) last_gfx_heaps: [usize; 2],
    /// Snapshot of `made` fresh-table offsets per stage (up to 4 stages, 8 tables/stage).
    /// `u8::MAX` in `last_made_len[i]` means stage `i` is ineligible for fast skip.
    pub(crate) last_made_len: [u8; 4],
    pub(crate) last_made: [[(u8, u32); STAGE_MADE_CAP]; 4],

    /// Vertex buffer dirty & bound-state bitmasks across all 32 IA slots.
    pub(crate) vb_dirty: u32,
    pub(crate) vb_bound_mask: u32,
    pub(crate) vb_refreshed_mask: u32,
    pub(crate) vb_epoch: u64,
    pub(crate) vb_views: [D3D12_VERTEX_BUFFER_VIEW; 32],

    /// Index buffer dirty & bound-state tracking.
    pub(crate) ib_dirty: bool,
    pub(crate) ib_bound: bool,
    pub(crate) ib_refreshed: bool,
    pub(crate) ib_epoch: u64,
    pub(crate) ib_view: D3D12_INDEX_BUFFER_VIEW,

    /// Fixed-function state deduplication bitmask (`FF_*`) for the current host list.
    pub(crate) host_ff_list: (usize, u64),
    pub(crate) host_ff_valid: u8,

    /// `HostList::epoch()` at which `targets_synced` and `last_depth_state` were established.
    pub(crate) targets_sync_epoch: u64,
    pub(crate) depth_sync_epoch: u64,

    /// Per-host-list set of already-kept PSO raw pointers (skips `HostList::bind_pipeline` mutex).
    pub(crate) bound_psos: [usize; BOUND_PSO_CACHE_LEN],
    pub(crate) bound_pso_len: u8,

    /// Cached `list.first_use` guards for the current `(host_list, heap)`.
    pub(crate) host_heap_buffers_heap: usize,
    pub(crate) host_heap_buffers_gpu: u64,
    pub(crate) host_heap_strides_heap: usize,
    pub(crate) host_heap_strides_gpu: u64,
    pub(crate) host_mark_views_heap: usize,
    pub(crate) host_mark_views_gpu: u64,
    pub(crate) host_batch_used: bool,
    pub(crate) host_window_used: bool,

    /// 4-entry MRU cache for `FreshTable` hits (bypasses `HashMap::get_mut`).
    pub(crate) fresh_mru: [FreshMruEntry; FRESH_MRU_LEN],
    pub(crate) fresh_mru_next: u8,

    /// 16-entry per-epoch cache for aligned/scratch root CBVs.
    pub(crate) root_cbv_cache: [RootCbvCacheEntry; ROOT_CBV_CACHE_LEN],
    pub(crate) root_cbv_epoch: u64,
    pub(crate) root_cbv_len: u8,
    pub(crate) root_cbv_next: u8,

    /// 8-entry per-epoch MRU for `root_srv_slots` (skips `HashMap::get` + `shadow.refresh`).
    pub(crate) root_srv_mru: [RootSrvMruEntry; ROOT_SRV_MRU_LEN],
    pub(crate) root_srv_epoch: u64,
    pub(crate) root_srv_len: u8,
    pub(crate) root_srv_next: u8,
}

impl Default for FastDrawState {
    fn default() -> Self {
        Self {
            gfx: FastRootBank::default(),
            cmp: FastRootBank::default(),
            root_args: FastRootArgs::default(),
            last_gfx_pso: 0,
            last_gfx_heaps: [0; 2],
            last_made_len: [u8::MAX; 4],
            last_made: [[(0, 0); STAGE_MADE_CAP]; 4],
            vb_dirty: u32::MAX,
            vb_bound_mask: 0,
            vb_refreshed_mask: 0,
            vb_epoch: 0,
            vb_views: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            ib_dirty: true,
            ib_bound: false,
            ib_refreshed: false,
            ib_epoch: 0,
            ib_view: D3D12_INDEX_BUFFER_VIEW::default(),
            host_ff_list: (0, 0),
            host_ff_valid: 0,
            targets_sync_epoch: 0,
            depth_sync_epoch: 0,
            bound_psos: [0; BOUND_PSO_CACHE_LEN],
            bound_pso_len: 0,
            host_heap_buffers_heap: 0,
            host_heap_buffers_gpu: 0,
            host_heap_strides_heap: 0,
            host_heap_strides_gpu: 0,
            host_mark_views_heap: 0,
            host_mark_views_gpu: 0,
            host_batch_used: false,
            host_window_used: false,
            fresh_mru: [FreshMruEntry::default(); FRESH_MRU_LEN],
            fresh_mru_next: 0,
            root_cbv_cache: [RootCbvCacheEntry::default(); ROOT_CBV_CACHE_LEN],
            root_cbv_epoch: 0,
            root_cbv_len: 0,
            root_cbv_next: 0,
            root_srv_mru: [RootSrvMruEntry::default(); ROOT_SRV_MRU_LEN],
            root_srv_epoch: 0,
            root_srv_len: 0,
            root_srv_next: 0,
        }
    }
}

impl FastDrawState {
    #[inline]
    pub(crate) fn bank(&self, compute: bool) -> &FastRootBank {
        if compute { &self.cmp } else { &self.gfx }
    }

    #[inline]
    pub(crate) fn bank_mut(&mut self, compute: bool) -> &mut FastRootBank {
        if compute { &mut self.cmp } else { &mut self.gfx }
    }

    /// Clears all state for `State::reset()`, preserving allocated heap buffers.
    pub(crate) fn reset(&mut self) {
        self.gfx.reset();
        self.cmp.reset();
        self.root_args.clear();
        self.invalidate_host_list_state();
        self.vb_dirty = u32::MAX;
        self.ib_dirty = true;
        self.clear_fresh_mru();
    }

    /// Invalidates all state tied to the current `HostList` recording (called on
    /// `follow_host_list` change, `replay`, and `reset`).
    #[inline]
    pub(crate) fn invalidate_host_list_state(&mut self) {
        self.root_args.clear();
        self.last_gfx_pso = 0;
        self.last_made_len = [u8::MAX; 4];
        self.vb_bound_mask = 0;
        self.vb_refreshed_mask = 0;
        self.vb_epoch = 0;
        self.ib_bound = false;
        self.ib_refreshed = false;
        self.ib_epoch = 0;
        self.host_ff_list = (0, 0);
        self.host_ff_valid = 0;
        self.targets_sync_epoch = 0;
        self.depth_sync_epoch = 0;
        self.bound_pso_len = 0;
        self.host_heap_buffers_heap = 0;
        self.host_heap_buffers_gpu = 0;
        self.host_heap_strides_heap = 0;
        self.host_heap_strides_gpu = 0;
        self.host_mark_views_heap = 0;
        self.host_mark_views_gpu = 0;
        self.host_batch_used = false;
        self.host_window_used = false;
        self.root_cbv_epoch = 0;
        self.root_cbv_len = 0;
        self.root_srv_epoch = 0;
        self.root_srv_len = 0;
    }

    #[inline]
    pub(crate) fn clear_root_args(&mut self) {
        self.root_args.clear();
        self.last_gfx_pso = 0;
        self.last_made_len = [u8::MAX; 4];
    }

    #[inline]
    pub(crate) fn clear_fresh_mru(&mut self) {
        for e in &mut self.fresh_mru {
            e.epoch = 0;
        }
        self.fresh_mru_next = 0;
        self.root_srv_epoch = 0;
        self.root_srv_len = 0;
    }

    /// Records `pso` as kept on the current host list; returns `true` if this is
    /// the first time (caller should invoke `HostList::bind_pipeline`), or `false`
    /// if already kept on this host list recording.
    #[inline]
    pub(crate) fn note_bound_pso(&mut self, pso: usize) -> bool {
        let len = usize::from(self.bound_pso_len);
        for &existing in &self.bound_psos[..len] {
            if existing == pso {
                return false;
            }
        }
        if len < BOUND_PSO_CACHE_LEN {
            self.bound_psos[len] = pso;
            self.bound_pso_len = (len + 1) as u8;
        }
        true
    }

    /// Checks whether `stage_idx`'s `made` table list equals the cached one from the
    /// previous graphics draw of the same PSO.
    #[inline]
    pub(crate) fn same_stage_made(&self, stage_idx: usize, made: &[(u8, u32)]) -> bool {
        if stage_idx >= 4 || made.len() > STAGE_MADE_CAP {
            return false;
        }
        let cached_len = self.last_made_len[stage_idx];
        if cached_len == u8::MAX || usize::from(cached_len) != made.len() {
            return false;
        }
        self.last_made[stage_idx][..made.len()] == *made
    }

    #[inline]
    pub(crate) fn record_stage_made(&mut self, stage_idx: usize, made: &[(u8, u32)]) {
        if stage_idx < 4 {
            if made.len() <= STAGE_MADE_CAP {
                self.last_made_len[stage_idx] = made.len() as u8;
                self.last_made[stage_idx][..made.len()].copy_from_slice(made);
            } else {
                self.last_made_len[stage_idx] = u8::MAX;
            }
        }
    }

    #[inline]
    pub(crate) fn lookup_fresh_mru(
        &self,
        key: (u64, u32, u64, bool),
        epoch: u64,
        plan: usize,
        tested_depth: usize,
        direct_len: u32,
        stores: bool,
        marked: bool,
    ) -> Option<(u32, bool)> {
        if epoch == 0 {
            return None;
        }
        for e in &self.fresh_mru {
            if e.epoch == epoch
                && e.key == key
                && e.plan == plan
                && e.direct_len == direct_len
                && e.stores == stores
                && e.marked == marked
                && e.tested_depth == tested_depth
            {
                return Some((e.first, e.depth));
            }
        }
        None
    }

    #[inline]
    pub(crate) fn store_fresh_mru(&mut self, entry: FreshMruEntry) {
        for e in &mut self.fresh_mru {
            if e.key == entry.key && e.plan == entry.plan && e.tested_depth == entry.tested_depth {
                *e = entry;
                return;
            }
        }
        let idx = usize::from(self.fresh_mru_next) & (FRESH_MRU_LEN - 1);
        self.fresh_mru[idx] = entry;
        self.fresh_mru_next = self.fresh_mru_next.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn lookup_root_cbv(&self, epoch: u64, address: u64) -> Option<u64> {
        if self.root_cbv_epoch != epoch || epoch == 0 {
            return None;
        }
        let len = usize::from(self.root_cbv_len);
        for e in &self.root_cbv_cache[..len] {
            if e.address == address {
                return Some(e.gpu);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn store_root_cbv(&mut self, epoch: u64, address: u64, gpu: u64) {
        if self.root_cbv_epoch != epoch {
            self.root_cbv_epoch = epoch;
            self.root_cbv_len = 0;
            self.root_cbv_next = 0;
        }
        let len = usize::from(self.root_cbv_len);
        for e in &mut self.root_cbv_cache[..len] {
            if e.address == address {
                e.gpu = gpu;
                return;
            }
        }
        if len < ROOT_CBV_CACHE_LEN {
            self.root_cbv_cache[len] = RootCbvCacheEntry { address, gpu };
            self.root_cbv_len = (len + 1) as u8;
        } else {
            let idx = usize::from(self.root_cbv_next) & (ROOT_CBV_CACHE_LEN - 1);
            self.root_cbv_cache[idx] = RootCbvCacheEntry { address, gpu };
            self.root_cbv_next = self.root_cbv_next.wrapping_add(1);
        }
    }

    #[inline]
    pub(crate) fn lookup_root_srv_mru(&self, epoch: u64, heap: usize, addr_key: u64) -> Option<u32> {
        if self.root_srv_epoch != epoch || epoch == 0 {
            return None;
        }
        let len = usize::from(self.root_srv_len);
        for e in &self.root_srv_mru[..len] {
            if e.heap == heap && e.addr_key == addr_key {
                return Some(e.slot_index);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn store_root_srv_mru(&mut self, epoch: u64, heap: usize, addr_key: u64, slot_index: u32) {
        if self.root_srv_epoch != epoch {
            self.root_srv_epoch = epoch;
            self.root_srv_len = 0;
            self.root_srv_next = 0;
        }
        let len = usize::from(self.root_srv_len);
        for e in &mut self.root_srv_mru[..len] {
            if e.heap == heap && e.addr_key == addr_key {
                e.slot_index = slot_index;
                return;
            }
        }
        if len < ROOT_SRV_MRU_LEN {
            self.root_srv_mru[len] = RootSrvMruEntry { heap, addr_key, slot_index };
            self.root_srv_len = (len + 1) as u8;
        } else {
            let idx = usize::from(self.root_srv_next) & (ROOT_SRV_MRU_LEN - 1);
            self.root_srv_mru[idx] = RootSrvMruEntry { heap, addr_key, slot_index };
            self.root_srv_next = self.root_srv_next.wrapping_add(1);
        }
    }

    /// Synchronizes fixed-function list tracking and returns whether `bit` is valid.
    #[inline]
    pub(crate) fn ff_check(&mut self, list_key: (usize, u64), bit: u8) -> bool {
        if self.host_ff_list != list_key {
            self.host_ff_list = list_key;
            self.host_ff_valid = 0;
            return false;
        }
        (self.host_ff_valid & bit) != 0
    }

    #[inline]
    pub(crate) fn ff_mark(&mut self, list_key: (usize, u64), bit: u8) {
        if self.host_ff_list != list_key {
            self.host_ff_list = list_key;
            self.host_ff_valid = bit;
        } else {
            self.host_ff_valid |= bit;
        }
    }
}

// =============================================================================
// 4. Bit-Exact Fixed-Function & View Comparators
// =============================================================================

#[inline]
pub(crate) fn vb_view_eq(a: D3D12_VERTEX_BUFFER_VIEW, b: D3D12_VERTEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation
        && a.SizeInBytes == b.SizeInBytes
        && a.StrideInBytes == b.StrideInBytes
}

#[inline]
pub(crate) fn ib_view_eq(a: D3D12_INDEX_BUFFER_VIEW, b: D3D12_INDEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.Format == b.Format
}

#[inline]
pub(crate) fn viewports_bit_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).all(|(x, y)| {
        x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
            && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
            && x.Width.to_bits() == y.Width.to_bits()
            && x.Height.to_bits() == y.Height.to_bits()
            && x.MinDepth.to_bits() == y.MinDepth.to_bits()
            && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
    })
}

#[inline]
pub(crate) fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).all(|(x, y)| {
        x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom
    })
}

#[inline]
pub(crate) fn opt_f32x4_bit_eq(a: Option<[f32; 4]>, b: Option<[f32; 4]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x[0].to_bits() == y[0].to_bits()
                && x[1].to_bits() == y[1].to_bits()
                && x[2].to_bits() == y[2].to_bits()
                && x[3].to_bits() == y[3].to_bits()
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn opt_f32x2_bit_eq(a: Option<[f32; 2]>, b: Option<[f32; 2]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x[0].to_bits() == y[0].to_bits() && x[1].to_bits() == y[1].to_bits(),
        _ => false,
    }
}

/// Yields maximal contiguous `(start_slot, end_slot_exclusive)` runs of set bits
/// in a 32-bit vertex-buffer mask (`emit_mask`).
#[inline]
pub(crate) fn for_each_contiguous_run(mut mask: u32, mut f: impl FnMut(usize, usize)) {
    while mask != 0 {
        let start = mask.trailing_zeros() as usize;
        let shifted = mask >> start;
        let run = shifted.trailing_ones() as usize;
        let end = start + run;
        f(start, end);
        let clear = if run >= 32 { u32::MAX } else { ((1u32 << run) - 1) << start };
        mask &= !clear;
    }
}

// =============================================================================
// 5. Lock-Free Per-Thread Cache for Append-Only `PLACED_TEXTURES`
// =============================================================================

const PLACED_TEX_SETS: usize = 256;

#[derive(Clone, Copy)]
struct PlacedTexEntry {
    address: u64,
    key: [u32; 14],
    resource: usize,
}

impl Default for PlacedTexEntry {
    fn default() -> Self {
        Self {
            address: 0,
            key: [0; 14],
            resource: 0,
        }
    }
}

/// 2-way set-associative (512-entry) lock-free per-thread cache for
/// `resource::PLACED_TEXTURES`.
///
/// Sound because `PLACED_TEXTURES` is strictly append-only (entries are never
/// removed or overwritten for the process lifetime).
pub(crate) struct PlacedTexCache {
    sets: [[PlacedTexEntry; 2]; PLACED_TEX_SETS],
    next_way: [u8; PLACED_TEX_SETS],
}

impl Default for PlacedTexCache {
    fn default() -> Self {
        Self {
            sets: [[PlacedTexEntry::default(); 2]; PLACED_TEX_SETS],
            next_way: [0; PLACED_TEX_SETS],
        }
    }
}

#[inline]
fn hash_placed_set(address: u64, key: &[u32; 14]) -> usize {
    // Mix address + dimension/width/height/format in 2 multiplies; full exact
    // `(address, key)` equality is always verified on lookup.
    let meta = (u64::from(key[4]) ^ (u64::from(key[6]) << 16))
        | (u64::from(key[8]) << 32)
        | (u64::from(key[0]) << 48);
    let h = (address ^ (address >> 12)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ meta.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((h ^ (h >> 29)) as usize) & (PLACED_TEX_SETS - 1)
}

impl PlacedTexCache {
    #[inline]
    pub(crate) fn get(&self, address: u64, key: &[u32; 14]) -> Option<usize> {
        let set = &self.sets[hash_placed_set(address, key)];
        let e0 = &set[0];
        if e0.address == address && e0.resource != 0 && e0.key == *key {
            return Some(e0.resource);
        }
        let e1 = &set[1];
        if e1.address == address && e1.resource != 0 && e1.key == *key {
            return Some(e1.resource);
        }
        None
    }

    #[inline]
    pub(crate) fn insert(&mut self, address: u64, key: [u32; 14], resource: usize) {
        if resource == 0 {
            return;
        }
        let idx = hash_placed_set(address, &key);
        let set = &mut self.sets[idx];
        if set[0].resource == 0 || (set[0].address == address && set[0].key == key) {
            set[0] = PlacedTexEntry { address, key, resource };
            return;
        }
        if set[1].resource == 0 || (set[1].address == address && set[1].key == key) {
            set[1] = PlacedTexEntry { address, key, resource };
            return;
        }
        let way = usize::from(self.next_way[idx] & 1);
        self.next_way[idx] = self.next_way[idx].wrapping_add(1);
        set[way] = PlacedTexEntry { address, key, resource };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::ffi::OsStr;
    use std::hint::black_box;
    use std::sync::Mutex;
    use std::time::Instant;

    /// Deterministic xorshift64* PRNG for reproducible fuzzing.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        #[inline]
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        #[inline]
        fn range(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    enum RefRoot {
        #[default]
        None,
        Table(u64),
        View(u64),
        Constants(Vec<u32>),
    }

    fn ref_set(roots: &mut Vec<RefRoot>, slot: u32, root: RefRoot) -> bool {
        let s = slot as usize;
        if roots.len() <= s {
            roots.resize(s + 1, RefRoot::None);
        }
        let changed = roots[s] != root;
        roots[s] = root;
        changed
    }

    fn ref_set_constants(roots: &mut Vec<RefRoot>, slot: u32, values: &[u32], offset: u32) -> bool {
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(RefRoot::Constants(_))) {
            changed = ref_set(roots, slot, RefRoot::Constants(Vec::new()));
        }
        if let RefRoot::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        changed
    }

    #[test]
    fn unset_pm4_fast_defaults_off() {
        assert!(!parse_env(None));
        assert!(!parse_env(Some(OsStr::new(""))));
        assert!(!parse_env(Some(OsStr::new("0"))));
        assert!(!parse_env(Some(OsStr::new("true"))));
        assert!(!parse_env(Some(OsStr::new("2"))));
        assert!(parse_env(Some(OsStr::new("1"))));
        if std::env::var_os("VICTORY_PM4_FAST").is_none_or(|v| v != "1") {
            assert!(!on(), "VICTORY_PM4_FAST must default to OFF when unset");
        }
    }

    #[test]
    fn root_bank_differential_fuzz_bit_identical() {
        let mut rng = Rng::new(0x51a7_9b12_f00d_cafe);
        let mut ref_roots: Vec<RefRoot> = Vec::new();
        let mut fast = FastRootBank::default();

        for step in 0..50_000u32 {
            // Periodically clear dirty masks to verify subsequent transitions set them.
            if step % 17 == 0 {
                fast.dirty_consts = 0;
                fast.dirty_tables = 0;
                fast.dirty_views = 0;
                fast.dirty_high = false;
            }
            let op = rng.range(100);
            // Exercise slots 0..16 heavily, 16..64 moderately, and 64..76 overflow.
            let slot: u32 = match rng.range(20) {
                0 => 64 + rng.range(12) as u32,
                1..=3 => rng.range(64) as u32,
                _ => rng.range(14) as u32,
            };
            let prev_kind = ref_roots.get(slot as usize).cloned().unwrap_or_default();

            match op {
                0..=1 => {
                    ref_roots.clear();
                    fast.reset();
                    assert_eq!(fast.dirty_consts, u64::MAX);
                    assert_eq!(fast.dirty_tables, u64::MAX);
                    assert_eq!(fast.dirty_views, u64::MAX);
                    assert!(fast.dirty_high);
                }
                2..=24 => {
                    let handle = if rng.range(4) == 0 { 0 } else { 0x1000_0000 + rng.range(6) * 32 };
                    let rc = ref_set(&mut ref_roots, slot, RefRoot::Table(handle));
                    let fc = fast.set_table(slot, handle);
                    assert_eq!(fc, rc, "step {step} set_table slot={slot}");
                    if fc {
                        if slot < 64 {
                            let bit = 1u64 << slot;
                            assert_ne!(fast.dirty_tables & bit, 0);
                            if matches!(prev_kind, RefRoot::Constants(_)) {
                                assert_ne!(fast.dirty_consts & bit, 0);
                            }
                            if matches!(prev_kind, RefRoot::View(_)) {
                                assert_ne!(fast.dirty_views & bit, 0);
                            }
                        } else {
                            assert!(fast.dirty_high);
                        }
                    }
                }
                25..=44 => {
                    let addr = 0x8000_0000 + rng.range(6) * 256;
                    let rc = ref_set(&mut ref_roots, slot, RefRoot::View(addr));
                    let fc = fast.set_view(slot, addr);
                    assert_eq!(fc, rc, "step {step} set_view slot={slot}");
                    if fc {
                        if slot < 64 {
                            let bit = 1u64 << slot;
                            assert_ne!(fast.dirty_views & bit, 0);
                            if matches!(prev_kind, RefRoot::Constants(_)) {
                                assert_ne!(fast.dirty_consts & bit, 0);
                            }
                            if matches!(prev_kind, RefRoot::Table(_)) {
                                assert_ne!(fast.dirty_tables & bit, 0);
                            }
                        } else {
                            assert!(fast.dirty_high);
                        }
                    }
                }
                45..=69 => {
                    let val = (rng.range(8) as u32).wrapping_mul(0x1111_0001);
                    let off = if rng.range(25) == 0 {
                        60 + rng.range(12) as u32
                    } else {
                        rng.range(16) as u32
                    };
                    let rc = ref_set_constants(&mut ref_roots, slot, &[val], off);
                    let fc = fast.set_constant_one(slot, val, off);
                    assert_eq!(fc, rc, "step {step} set_constant_one slot={slot} off={off}");
                    if fc {
                        if slot < 64 {
                            assert_ne!(fast.dirty_consts & (1u64 << slot), 0);
                        } else {
                            assert!(fast.dirty_high);
                        }
                    }
                }
                _ => {
                    let len = match rng.range(16) {
                        0 => 0usize,
                        1 => 16 + rng.range(56) as usize, // exercises >64 spill
                        _ => 1 + rng.range(8) as usize,
                    };
                    let off = if rng.range(20) == 0 {
                        rng.range(24) as u32
                    } else {
                        rng.range(8) as u32
                    };
                    let vals: Vec<u32> = (0..len).map(|_| rng.range(6) as u32).collect();
                    let rc = ref_set_constants(&mut ref_roots, slot, &vals, off);
                    let fc = fast.set_constants(slot, &vals, off);
                    assert_eq!(fc, rc, "step {step} set_constants slot={slot} off={off} len={len}");
                    if fc {
                        if slot < 64 {
                            assert_ne!(fast.dirty_consts & (1u64 << slot), 0);
                        } else {
                            assert!(fast.dirty_high);
                        }
                    }
                }
            }

            // Periodically verify full register file equivalence across all 76 slots.
            if step % 25 == 0 {
                for s in 0..76u8 {
                    let expected = ref_roots.get(usize::from(s)).cloned().unwrap_or_default();
                    match expected {
                        RefRoot::None => {
                            assert_eq!(fast.table(s), None);
                            assert_eq!(fast.view(s), None);
                            assert_eq!(fast.constants(s), None);
                            assert_eq!(fast.const_dword(s, 0), None);
                        }
                        RefRoot::Table(h) => {
                            assert_eq!(fast.table(s), Some(h));
                            assert_eq!(fast.view(s), None);
                            assert_eq!(fast.constants(s), None);
                        }
                        RefRoot::View(a) => {
                            assert_eq!(fast.view(s), Some(a));
                            assert_eq!(fast.table(s), None);
                            assert_eq!(fast.constants(s), None);
                        }
                        RefRoot::Constants(ref v) => {
                            assert_eq!(fast.constants(s), Some(v.as_slice()));
                            assert_eq!(fast.table(s), None);
                            assert_eq!(fast.view(s), None);
                            for d in 0..v.len().min(8) {
                                assert_eq!(fast.const_dword(s, d as u32), Some(v[d]));
                            }
                            assert_eq!(fast.const_dword(s, (v.len() + 3) as u32), Some(0));
                        }
                    }
                }
                // Verify `for_each_active` matches exact slot order.
                let mut ref_active = Vec::new();
                for (i, r) in ref_roots.iter().enumerate() {
                    match r {
                        RefRoot::View(a) => ref_active.push((0u8, i, *a, Vec::new())),
                        RefRoot::Table(h) => ref_active.push((1u8, i, *h, Vec::new())),
                        RefRoot::Constants(c) => ref_active.push((2u8, i, 0, c.clone())),
                        RefRoot::None => {}
                    }
                }
                let mut fast_active = Vec::new();
                fast.for_each_active(|i, entry| match entry {
                    ActiveRoot::View(a) => fast_active.push((0u8, i, a, Vec::new())),
                    ActiveRoot::Table(h) => fast_active.push((1u8, i, h, Vec::new())),
                    ActiveRoot::Constants(c) => fast_active.push((2u8, i, 0, c.to_vec())),
                });
                assert_eq!(fast_active, ref_active, "for_each_active mismatch at step {step}");
            }
        }
    }

    #[test]
    fn fast_root_args_differential_fuzz_with_compute_indirect_reset() {
        let mut rng = Rng::new(0xdead_beef_1234_5678);
        let mut legacy = crate::root_args::RootArgs::default();
        let mut fast = FastRootArgs::default();
        let kinds = [Kind::Cbv, Kind::Srv, Kind::Uav, Kind::Table];
        let const_pool: [Vec<u32>; 6] = [
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 5],
            vec![1, 2, 3],
            vec![42; 16],
            vec![99; 64],
            vec![7; 72], // >64 overflow case
        ];

        for step in 0..20_000u32 {
            match rng.range(100) {
                0..=3 => {
                    // Root signature switch / ExecuteIndirect / replay / reset.
                    legacy.clear();
                    fast.clear();
                }
                4..=45 => {
                    // Graphics root constants (include >4 params and param >= 64 overflow).
                    let param = match rng.range(20) {
                        0 => 64 + rng.range(4) as u32,
                        1..=2 => rng.range(6) as u32,
                        _ => rng.range(3) as u32,
                    };
                    let vals = &const_pool[rng.range(const_pool.len() as u64) as usize];
                    let le = legacy.constants(param, vals);
                    let fe = fast.constants(param, vals);
                    assert_eq!(fe, le, "step {step} constants param={param} len={}", vals.len());
                }
                46..=89 => {
                    // Graphics root views.
                    let param = if rng.range(20) == 0 {
                        64 + rng.range(4) as u32
                    } else {
                        rng.range(16) as u32
                    };
                    let kind = kinds[rng.range(4) as usize];
                    let value = 0x4000_0000 + rng.range(5) * 0x100;
                    let le = legacy.view(param, kind, value);
                    let fe = fast.view(param, kind, value);
                    assert_eq!(fe, le, "step {step} view param={param} kind={kind:?}");
                }
                _ => {
                    // Simulate generation wraparound edge case explicitly.
                    fast.const_gen = u32::MAX - 1;
                    fast.clear();
                    legacy.clear();
                    assert_eq!(fast.constants(0, &[1, 2]), legacy.constants(0, &[1, 2]));
                    fast.clear();
                    legacy.clear();
                    assert_eq!(fast.constants(0, &[1, 2]), legacy.constants(0, &[1, 2]));
                }
            }
        }
        fast.flush_counts();
    }

    #[test]
    fn dirty_bitmask_draw_validation_and_multi_stage_equivalence() {
        // Simulates 10,000 draws with multi-stage pipelines (VS + PS sharing
        // overlapping root constant and table slots), partial overwrites,
        // compute/graphics interleaving, PSO A/B switches, host-list cuts,
        // indirect executions, mid-bind draw drops, VB/IB dirty bitmasks, and
        // bit-exact fixed-function state deduplication (-0.0 vs +0.0).
        #[derive(Clone)]
        struct SimStage {
            param: u32,
            dwords: u32,
            // (dst_index, is_table, slot, dword)
            layout: Vec<(usize, bool, u8, u32)>,
            const_mask: u64,
            table_mask: u64,
        }
        impl SimStage {
            fn new(param: u32, dwords: u32, layout: Vec<(usize, bool, u8, u32)>) -> Self {
                let mut const_mask = 0u64;
                let mut table_mask = 0u64;
                for &(_, is_table, slot, _) in &layout {
                    if is_table {
                        table_mask |= 1u64 << slot;
                    } else {
                        const_mask |= 1u64 << slot;
                    }
                }
                Self { param, dwords, layout, const_mask, table_mask }
            }
        }
        struct SimPso {
            id: usize,
            root_sig: usize,
            vb_slots: u32,
            stages: Vec<SimStage>,
            all_const_mask: u64,
            all_table_mask: u64,
        }
        let make_pso = |id: usize, root_sig: usize, vb_slots: u32, stages: Vec<SimStage>| -> SimPso {
            let all_const_mask = stages.iter().fold(0u64, |a, s| a | s.const_mask);
            let all_table_mask = stages.iter().fold(0u64, |a, s| a | s.table_mask);
            SimPso { id, root_sig, vb_slots, stages, all_const_mask, all_table_mask }
        };

        // PSO 0 & 1 share root_sig 100 and BOTH VS & PS read constant slot 0!
        let psos = [
            make_pso(
                0x1001,
                100,
                0b0011,
                vec![
                    SimStage::new(0, 6, vec![(0, false, 0, 0), (1, false, 0, 1), (2, false, 1, 0), (3, true, 2, 0), (4, false, 3, 0), (5, false, 3, 1)]),
                    SimStage::new(1, 4, vec![(0, false, 0, 1), (1, false, 4, 0), (2, true, 5, 0), (3, true, 2, 0)]),
                ],
            ),
            make_pso(
                0x1002,
                100,
                0b0101,
                vec![
                    SimStage::new(0, 4, vec![(0, false, 0, 0), (1, false, 1, 0), (2, true, 2, 0), (3, false, 6, 0)]),
                    SimStage::new(1, 3, vec![(0, false, 4, 0), (1, false, 4, 1), (2, true, 5, 0)]),
                ],
            ),
            make_pso(
                0x2001,
                200,
                0b0000, // vertex-pulling / mesh shader (0 VB slots)
                vec![
                    SimStage::new(0, 4, vec![(0, false, 0, 0), (1, false, 0, 1), (2, false, 0, 2), (3, true, 2, 0)]),
                ],
            ),
        ];

        let mut rng = Rng::new(0xcafe_babe_7777_8888);
        let mut fast = FastDrawState::default();
        let mut ref_gfx: Vec<RefRoot> = Vec::new();
        let mut ref_cmp: Vec<RefRoot> = Vec::new();

        // Effective GPU states for baseline vs fast
        let mut base_gpu_consts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut fast_gpu_consts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut base_gpu_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut fast_gpu_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut title_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut base_root_sig = 0usize;
        let mut fast_root_sig = 0usize;
        let mut list_epoch = 1u64;
        let mut rec_epoch = 1u64;
        let mut gathers_base = 0u64;
        let mut gathers_fast = 0u64;
        let mut vb_calls_base = 0u64;
        let mut vb_calls_fast = 0u64;

        let mut cur_pso = 0usize;
        for step in 0..10_000u32 {
            match rng.range(100) {
                0..=1 => {
                    // List reset / host-list cut.
                    rec_epoch += 1;
                    list_epoch += 1;
                    ref_gfx.clear();
                    ref_cmp.clear();
                    fast.reset();
                    title_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                    base_gpu_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                    fast_gpu_vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                    base_gpu_consts.clear();
                    fast_gpu_consts.clear();
                    base_root_sig = 0;
                    fast_root_sig = 0;
                    continue;
                }
                2..=4 => {
                    // ExecuteIndirect invalidates root args & bumps epoch.
                    list_epoch += 1;
                    fast.clear_root_args();
                    base_gpu_consts.clear();
                    fast_gpu_consts.clear();
                    continue;
                }
                5..=14 => {
                    // Interleaved compute writes must never touch gfx dirty masks or state.
                    let slot = rng.range(8) as u32;
                    let val = rng.range(100) as u32;
                    let rc = ref_set_constants(&mut ref_cmp, slot, &[val], 0);
                    let fc = fast.cmp.set_constant_one(slot, val, 0);
                    assert_eq!(fc, rc);
                    continue;
                }
                15..=34 => {
                    // Modify 1 graphics constant dword (hot per-draw case).
                    let slot = [0u32, 1, 3, 4, 6][rng.range(5) as usize];
                    let off = rng.range(3) as u32;
                    let val = rng.range(8) as u32;
                    let rc = ref_set_constants(&mut ref_gfx, slot, &[val], off);
                    let fc = fast.gfx.set_constant_one(slot, val, off);
                    assert_eq!(fc, rc);
                }
                35..=44 => {
                    // Modify a graphics descriptor table.
                    let slot = [2u32, 5][rng.range(2) as usize];
                    let handle = 0x2000_0000 + rng.range(4) * 32;
                    let rc = ref_set(&mut ref_gfx, slot, RefRoot::Table(handle));
                    let fc = fast.gfx.set_table(slot, handle);
                    assert_eq!(fc, rc);
                }
                45..=52 => {
                    // Modify 1 vertex buffer slot.
                    let s = rng.range(4) as usize;
                    let v = D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: 0x3000_0000 + rng.range(4) * 0x1000,
                        SizeInBytes: 4096,
                        StrideInBytes: 32,
                    };
                    if !vb_view_eq(title_vbs[s], v) {
                        title_vbs[s] = v;
                        fast.vb_dirty |= 1u32 << s;
                        fast.vb_refreshed_mask &= !(1u32 << s);
                    }
                }
                53..=57 => {
                    // Switch PSO.
                    cur_pso = rng.range(psos.len() as u64) as usize;
                }
                58..=60 => {
                    // Intervening copy bumps list_epoch (forces VB re-refresh, still deduplicates IASetVertexBuffers).
                    list_epoch += 1;
                }
                _ => {}
            }

            let pso = &psos[cur_pso];
            let heaps = [0x1111usize, 0x2222usize];
            // Simulated mid-bind drop on ~2% of draws.
            let drop_mid_bind = rng.range(50) == 0;
            // Simulated fresh-table offset for slot 2 on ~10% of draws.
            let made_s0: Vec<(u8, u32)> = if rng.range(10) == 0 {
                vec![(2, (rng.range(3) as u32) * 32)]
            } else {
                Vec::new()
            };

            // --- Root signature check ---
            if base_root_sig != pso.root_sig {
                base_root_sig = pso.root_sig;
                base_gpu_consts.clear();
            }
            if fast_root_sig != pso.root_sig {
                fast_root_sig = pso.root_sig;
                fast.clear_root_args();
                fast_gpu_consts.clear();
            }

            // --- Baseline gather for every stage ---
            let mut base_stage_vals = Vec::new();
            for (si, st) in pso.stages.iter().enumerate() {
                gathers_base += 1;
                let mut vals = vec![0u32; st.dwords as usize];
                let made = if si == 0 { made_s0.as_slice() } else { &[] };
                for &(idx, is_table, slot, dword) in &st.layout {
                    vals[idx] = if is_table {
                        if let Some(&(_, off)) = made.iter().find(|m| m.0 == slot) {
                            off
                        } else if let Some(RefRoot::Table(h)) = ref_gfx.get(usize::from(slot)) {
                            h.wrapping_sub(0x2000_0000) as u32
                        } else {
                            0
                        }
                    } else if let Some(RefRoot::Constants(c)) = ref_gfx.get(usize::from(slot)) {
                        c.get(dword as usize).copied().unwrap_or(0)
                    } else {
                        0
                    };
                }
                base_stage_vals.push(vals);
            }

            // --- Fast dirty-bitmask bind ---
            let same_gfx_pso = fast.last_gfx_pso == pso.id && fast.last_gfx_heaps == heaps;
            let mut dropped = false;
            for (si, st) in pso.stages.iter().enumerate() {
                if drop_mid_bind && si == 1 {
                    fast.last_gfx_pso = 0;
                    dropped = true;
                    break;
                }
                let made = if si == 0 { made_s0.as_slice() } else { &[] };
                let fast_skip = same_gfx_pso
                    && (fast.gfx.dirty_consts & st.const_mask) == 0
                    && (fast.gfx.dirty_tables & st.table_mask) == 0
                    && fast.same_stage_made(si, made)
                    && fast.root_args.has_inline_constants(st.param, st.dwords);
                if fast_skip {
                    fast.root_args.note_constants_skipped();
                } else {
                    gathers_fast += 1;
                    let mut vals = vec![0u32; st.dwords as usize];
                    for &(idx, is_table, slot, dword) in &st.layout {
                        vals[idx] = if is_table {
                            if let Some(&(_, off)) = made.iter().find(|m| m.0 == slot) {
                                off
                            } else if let Some(h) = fast.gfx.table(slot) {
                                h.wrapping_sub(0x2000_0000) as u32
                            } else {
                                0
                            }
                        } else {
                            fast.gfx.const_dword(slot, dword).unwrap_or(0)
                        };
                    }
                    assert_eq!(vals, base_stage_vals[si], "step {step} stage {si} gathered user_data mismatch");
                    if fast.root_args.constants(st.param, &vals) {
                        fast_gpu_consts.insert(st.param, vals);
                    }
                    fast.record_stage_made(si, made);
                }
                // Apply baseline to base_gpu_consts for same stages executed.
                base_gpu_consts.insert(st.param, base_stage_vals[si].clone());
            }
            if !dropped {
                fast.last_gfx_pso = pso.id;
                fast.last_gfx_heaps = heaps;
                fast.gfx.dirty_consts &= !pso.all_const_mask;
                fast.gfx.dirty_tables &= !pso.all_table_mask;

                // Assert EVERY stage's effective GPU constants are 100% bit-identical!
                for st in &pso.stages {
                    assert_eq!(
                        fast_gpu_consts.get(&st.param),
                        base_gpu_consts.get(&st.param),
                        "step {step} pso {:#x} param {} effective GPU constants diverged",
                        pso.id,
                        st.param
                    );
                }

                // --- Vertex buffers: baseline vs dirty-bitmask contiguous runs ---
                if pso.vb_slots != 0 {
                    vb_calls_base += 1;
                    for s in 0..32 {
                        if (pso.vb_slots & (1u32 << s)) != 0 {
                            base_gpu_vbs[s] = title_vbs[s];
                        }
                    }
                    let need_mask = if fast.vb_epoch != list_epoch {
                        fast.vb_epoch = list_epoch;
                        fast.vb_refreshed_mask = 0;
                        pso.vb_slots
                    } else {
                        pso.vb_slots & (!(fast.vb_refreshed_mask & fast.vb_bound_mask) | fast.vb_dirty)
                    };
                    if need_mask != 0 {
                        let mut emit_mask = 0u32;
                        let mut m = need_mask;
                        while m != 0 {
                            let s = m.trailing_zeros() as usize;
                            let bit = 1u32 << s;
                            m &= m - 1;
                            if (fast.vb_bound_mask & bit) == 0 || !vb_view_eq(fast.vb_views[s], title_vbs[s]) {
                                fast.vb_views[s] = title_vbs[s];
                                emit_mask |= bit;
                            }
                            fast.vb_bound_mask |= bit;
                            fast.vb_refreshed_mask |= bit;
                            fast.vb_dirty &= !bit;
                        }
                        if emit_mask != 0 {
                            for_each_contiguous_run(emit_mask, |start, end| {
                                vb_calls_fast += 1;
                                fast_gpu_vbs[start..end].copy_from_slice(&fast.vb_views[start..end]);
                            });
                        }
                    }
                    for s in 0..32 {
                        if (pso.vb_slots & (1u32 << s)) != 0 {
                            assert!(
                                vb_view_eq(fast_gpu_vbs[s], base_gpu_vbs[s]),
                                "step {step} VB slot {s} diverged"
                            );
                        }
                    }
                }
            }
            let _ = rec_epoch;
        }

        // Confirm substantial skipping occurred in both user_data gathers and VB binds.
        assert!(
            gathers_fast < gathers_base,
            "expected dirty-mask skips ({gathers_fast} vs {gathers_base})"
        );
        assert!(
            vb_calls_fast < vb_calls_base,
            "expected VB dirty-mask skips ({vb_calls_fast} vs {vb_calls_base})"
        );
    }

    #[test]
    fn contiguous_runs_and_bit_exact_fixed_function_dedup() {
        let mut runs = Vec::new();
        for_each_contiguous_run(0, |a, b| runs.push((a, b)));
        assert!(runs.is_empty());

        for_each_contiguous_run(u32::MAX, |a, b| runs.push((a, b)));
        assert_eq!(runs, vec![(0, 32)]);

        runs.clear();
        for_each_contiguous_run(0b1000_0000_0000_0000_0000_0000_0011_0101u32, |a, b| {
            runs.push((a, b));
        });
        assert_eq!(runs, vec![(0, 1), (2, 3), (4, 6), (31, 32)]);

        // Bit-exact float checks: -0.0 and +0.0 must compare NOT equal!
        let vp_pos = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp_neg = D3D12_VIEWPORT { TopLeftX: -0.0, ..vp_pos };
        assert!(viewports_bit_eq(&[vp_pos], &[vp_pos]));
        assert!(!viewports_bit_eq(&[vp_pos], &[vp_neg]));
        assert!(!opt_f32x4_bit_eq(Some([0.0, 0.0, 0.0, 0.0]), Some([-0.0, 0.0, 0.0, 0.0])));
        assert!(!opt_f32x2_bit_eq(Some([0.0, 1.0]), Some([-0.0, 1.0])));
        assert!(rects_eq(
            &[RECT { left: 0, top: 0, right: 1920, bottom: 1080 }],
            &[RECT { left: 0, top: 0, right: 1920, bottom: 1080 }]
        ));
    }

    #[test]
    fn placed_tex_cache_and_mru_caches_equivalence() {
        let mut rng = Rng::new(0x1337_cafe_9999_0001);
        let mut ref_map: BTreeMap<(u64, [u32; 14]), usize> = BTreeMap::new();
        let mut cache = PlacedTexCache::default();

        // Populate 400 textures (>256 slots to exercise hash collisions/evictions).
        let mut keys = Vec::with_capacity(400);
        for i in 0..400usize {
            let addr = 0x7_0000_0000 + (i as u64) * 0x10000;
            let mut desc = [0u32; 14];
            desc[0] = 3;
            desc[4] = 256 << (i % 4);
            desc[6] = 256 << ((i + 1) % 4);
            desc[8] = 71 + (i % 10) as u32;
            let res = 0x5555_0000 + i * 64;
            ref_map.insert((addr, desc), res);
            keys.push((addr, desc, res));
        }
        let mut hits = 0u64;
        for _ in 0..10_000 {
            let idx = if rng.range(10) < 8 {
                rng.range(64) as usize
            } else {
                rng.range(400) as usize
            };
            let (addr, desc, expected) = keys[idx];
            if let Some(got) = cache.get(addr, &desc) {
                assert_eq!(got, expected);
                hits += 1;
            } else {
                let got = *ref_map.get(&(addr, desc)).unwrap();
                assert_eq!(got, expected);
                cache.insert(addr, desc, got);
            }
        }
        assert!(hits > 7_000, "expected high hit rate on hot working set, got {hits}/10000");

        // FreshMruEntry, root_cbv_cache, root_srv_mru, and bound_psos epoch/invalidation tests.
        let mut f = FastDrawState::default();
        let entry = FreshMruEntry {
            key: (0x1000, 8, 0xabcd, false),
            first: 42,
            epoch: 7,
            plan: 0x9999,
            tested_depth: 0x8888,
            direct_len: 3,
            stores: false,
            marked: true,
            depth: true,
        };
        f.store_fresh_mru(entry);
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, false), 7, 0x9999, 0x8888, 3, false, true), Some((42, true)));
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, true), 7, 0x9999, 0x8888, 3, false, true), None); // group_conflict mismatch
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, false), 8, 0x9999, 0x8888, 3, false, true), None); // epoch mismatch
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, false), 7, 0x9999, 0x7777, 3, false, true), None); // tested_depth mismatch
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, false), 7, 0x9999, 0x8888, 3, true, true), None); // stores mismatch
        f.clear_fresh_mru();
        assert_eq!(f.lookup_fresh_mru((0x1000, 8, 0xabcd, false), 7, 0x9999, 0x8888, 3, false, true), None);

        f.store_root_cbv(10, 0x2000, 0x9_2000);
        assert_eq!(f.lookup_root_cbv(10, 0x2000), Some(0x9_2000));
        assert_eq!(f.lookup_root_cbv(11, 0x2000), None);
        f.store_root_srv_mru(10, 0x1111, 0x3000, 77);
        assert_eq!(f.lookup_root_srv_mru(10, 0x1111, 0x3000), Some(77));
        assert_eq!(f.lookup_root_srv_mru(10, 0x1111, 0x3000 | (1u64 << 63)), None);
        assert_eq!(f.lookup_root_srv_mru(11, 0x1111, 0x3000), None);

        assert!(f.note_bound_pso(0xaa));
        assert!(!f.note_bound_pso(0xaa));
        for i in 1..=20 {
            let _ = f.note_bound_pso(0xaa + i);
        }
        // Overflow beyond 16 entries conservatively returns true (calls bind_pipeline).
        assert!(f.note_bound_pso(0xaa + 19));
    }

    #[test]
    fn draw_state_register_file_off_vs_on_parity() {
        // Exercises real `crate::draw::State` register setters/rebinds/reset
        // with `VICTORY_PM4_FAST` OFF vs ON.
        let run_seq = |fast_on: bool| -> ([u64; 2], [u64; 2]) {
            let _guard = TestGuard::set(fast_on);
            let mut s = crate::draw::State::default();
            s.set_table(false, 0, 0x1000);
            s.set_table(false, 0, 0x1000); // no-op
            s.set_table(false, 1, 0x2000);
            s.set_view(false, 2, 0x3000);
            s.set_view(false, 2, 0x3000); // no-op
            s.set_constants(false, 3, &[10, 20, 30, 40], 0);
            s.set_constants(false, 3, &[10, 20, 30, 40], 0); // no-op
            s.set_constants(false, 3, &[99], 2);
            s.set_constants(true, 0, &[1, 2], 4);
            s.set_constants(true, 0, &[1, 2], 4); // no-op
            let before = s.rebinds();
            s.reset(std::ptr::null());
            s.set_constants(false, 3, &[10], 0);
            let after = s.rebinds();
            (before, after)
        };
        assert_eq!(run_seq(false), run_seq(true));
    }

    #[test]
    fn bench_pm4_fast_per_draw_speedup() {
        // Calibrated HEAVY/BOAT workload: 4,500 draws/frame x 200 frames = 900,000 draws.
        // Typical pass runs 24 draws per PSO, changing 1 per-object constant dword per draw
        // while keeping pipeline, tables, VBs, IBs, and shared root views steady.
        const FRAMES: usize = 200;
        const DRAWS_PER_FRAME: usize = 4_500;
        const RUN_LEN: usize = 24;

        // 1. Register writes + user_data gather + RootArgs comparison (VS 16 dwords + PS 12 dwords)
        let vs_layout: [(usize, bool, u8, u32); 16] = [
            (0, false, 0, 0), (1, false, 0, 1), (2, false, 0, 2), (3, false, 0, 3),
            (4, false, 1, 0), (5, false, 1, 1), (6, false, 1, 2), (7, false, 1, 3),
            (8, false, 2, 0), (9, false, 2, 1), (10, false, 2, 2), (11, false, 2, 3),
            (12, true, 3, 0), (13, true, 4, 0), (14, true, 5, 0), (15, true, 6, 0),
        ];
        let ps_layout: [(usize, bool, u8, u32); 12] = [
            (0, false, 1, 0), (1, false, 1, 1), (2, false, 1, 2), (3, false, 1, 3),
            (4, false, 2, 0), (5, false, 2, 1), (6, false, 2, 2), (7, false, 2, 3),
            (8, true, 3, 0), (9, true, 4, 0), (10, true, 5, 0), (11, true, 6, 0),
        ];
        let vs_const_mask: u64 = (1 << 0) | (1 << 1) | (1 << 2);
        let ps_const_mask: u64 = (1 << 1) | (1 << 2);
        let all_table_mask: u64 = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6);

        let t0 = Instant::now();
        let mut legacy_acc = 0u64;
        {
            let mut roots: Vec<RefRoot> = Vec::new();
            let mut rargs = crate::root_args::RootArgs::default();
            let mut vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            for f in 0..FRAMES {
                roots.clear();
                rargs.clear();
                let mut cur_sig = 0usize;
                for d in 0..DRAWS_PER_FRAME {
                    if d % RUN_LEN == 0 {
                        let sig = 1 + ((d / RUN_LEN) % 3);
                        if sig != cur_sig {
                            cur_sig = sig;
                            rargs.clear();
                        }
                        ref_set(&mut roots, 3, RefRoot::Table(0x1000_0000 + ((d as u64) & 0xff) * 32));
                        ref_set(&mut roots, 4, RefRoot::Table(0x1000_8000));
                        ref_set(&mut roots, 5, RefRoot::Table(0x1001_0000));
                        ref_set(&mut roots, 6, RefRoot::Table(0x1001_8000));
                        ref_set_constants(&mut roots, 1, &[1, 2, 3, (f + d) as u32], 0);
                        ref_set_constants(&mut roots, 2, &[10, 20, 30, 40], 0);
                        vbs[0] = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x4000_0000 + (d as u64) * 64, SizeInBytes: 65536, StrideInBytes: 32 };
                        vbs[1] = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x4010_0000, SizeInBytes: 65536, StrideInBytes: 16 };
                    }
                    // Per-draw: change only VS object constant slot 0 dword 0 (PS untouched!).
                    ref_set_constants(&mut roots, 0, &[d as u32], 0);

                    // Legacy bind: gather VS + PS user_data unconditionally + RootArgs linear find + 32-slot VB scan
                    let mut vs_room = [0u32; 64];
                    for &(idx, is_t, slot, dw) in &vs_layout {
                        vs_room[idx] = match roots.get(usize::from(slot)) {
                            Some(RefRoot::Table(h)) if is_t => h.wrapping_sub(0x1000_0000) as u32,
                            Some(RefRoot::Constants(c)) if !is_t => c.get(dw as usize).copied().unwrap_or(0),
                            _ => 0,
                        };
                    }
                    if rargs.constants(0, &vs_room[..16]) {
                        legacy_acc = legacy_acc.wrapping_add(u64::from(vs_room[0]));
                    }
                    let mut ps_room = [0u32; 64];
                    for &(idx, is_t, slot, dw) in &ps_layout {
                        ps_room[idx] = match roots.get(usize::from(slot)) {
                            Some(RefRoot::Table(h)) if is_t => h.wrapping_sub(0x1000_0000) as u32,
                            Some(RefRoot::Constants(c)) if !is_t => c.get(dw as usize).copied().unwrap_or(0),
                            _ => 0,
                        };
                    }
                    if rargs.constants(1, &ps_room[..12]) {
                        legacy_acc = legacy_acc.wrapping_add(u64::from(ps_room[0]));
                    }
                    for p in 2..6u32 {
                        if rargs.view(p, Kind::Cbv, 0x9000_0000 + u64::from(p) * 256) {
                            legacy_acc = legacy_acc.wrapping_add(1);
                        }
                    }
                    // Legacy 32-slot VB scan
                    let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                    let p_slots = 0b11u32;
                    let mut cnt = 0usize;
                    for (slot, (dst, &v)) in views.iter_mut().zip(&vbs).enumerate() {
                        if p_slots & (1 << slot) == 0 {
                            continue;
                        }
                        cnt = slot + 1;
                        *dst = v;
                    }
                    legacy_acc = legacy_acc.wrapping_add(cnt as u64 + views[0].BufferLocation);
                }
            }
        }
        let legacy_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut fast_acc = 0u64;
        {
            let mut fast = FastDrawState::default();
            let mut vbs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let heaps = [0x1111usize, 0x2222usize];
            for f in 0..FRAMES {
                fast.reset();
                let mut cur_sig = 0usize;
                let mut cur_pso = 0usize;
                let epoch = (f + 1) as u64;
                for d in 0..DRAWS_PER_FRAME {
                    if d % RUN_LEN == 0 {
                        let sig = 1 + ((d / RUN_LEN) % 3);
                        if sig != cur_sig {
                            cur_sig = sig;
                            fast.clear_root_args();
                        }
                        cur_pso = 0x1000 + ((d / RUN_LEN) % 6);
                        fast.gfx.set_table(3, 0x1000_0000 + ((d as u64) & 0xff) * 32);
                        fast.gfx.set_table(4, 0x1000_8000);
                        fast.gfx.set_table(5, 0x1001_0000);
                        fast.gfx.set_table(6, 0x1001_8000);
                        fast.gfx.set_constants(1, &[1, 2, 3, (f + d) as u32], 0);
                        fast.gfx.set_constants(2, &[10, 20, 30, 40], 0);
                        vbs[0] = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x4000_0000 + (d as u64) * 64, SizeInBytes: 65536, StrideInBytes: 32 };
                        vbs[1] = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x4010_0000, SizeInBytes: 65536, StrideInBytes: 16 };
                        fast.vb_dirty |= 0b11;
                        fast.vb_refreshed_mask &= !0b11;
                    }
                    fast.gfx.set_constant_one(0, d as u32, 0);

                    let same_pso = fast.last_gfx_pso == cur_pso && fast.last_gfx_heaps == heaps;
                    // VS stage (slot 0 changed -> gather VS)
                    if !(same_pso
                        && (fast.gfx.dirty_consts & vs_const_mask) == 0
                        && (fast.gfx.dirty_tables & all_table_mask) == 0
                        && fast.root_args.has_inline_constants(0, 16))
                    {
                        let mut vs_room = [0u32; 16];
                        for &(idx, is_t, slot, dw) in &vs_layout {
                            vs_room[idx] = if is_t {
                                fast.gfx.table(slot).map_or(0, |h| h.wrapping_sub(0x1000_0000) as u32)
                            } else {
                                fast.gfx.const_dword(slot, dw).unwrap_or(0)
                            };
                        }
                        if fast.root_args.constants(0, &vs_room) {
                            fast_acc = fast_acc.wrapping_add(u64::from(vs_room[0]));
                        }
                    } else {
                        fast.root_args.note_constants_skipped();
                    }
                    // PS stage (slots 1,2,3..6 UNCHANGED -> dirty-bitmask SKIPS entire gather!)
                    if !(same_pso
                        && (fast.gfx.dirty_consts & ps_const_mask) == 0
                        && (fast.gfx.dirty_tables & all_table_mask) == 0
                        && fast.root_args.has_inline_constants(1, 12))
                    {
                        let mut ps_room = [0u32; 12];
                        for &(idx, is_t, slot, dw) in &ps_layout {
                            ps_room[idx] = if is_t {
                                fast.gfx.table(slot).map_or(0, |h| h.wrapping_sub(0x1000_0000) as u32)
                            } else {
                                fast.gfx.const_dword(slot, dw).unwrap_or(0)
                            };
                        }
                        if fast.root_args.constants(1, &ps_room) {
                            fast_acc = fast_acc.wrapping_add(u64::from(ps_room[0]));
                        }
                    } else {
                        fast.root_args.note_constants_skipped();
                    }
                    for p in 2..6u32 {
                        if fast.root_args.view(p, Kind::Cbv, 0x9000_0000 + u64::from(p) * 256) {
                            fast_acc = fast_acc.wrapping_add(1);
                        }
                    }
                    fast.last_gfx_pso = cur_pso;
                    fast.last_gfx_heaps = heaps;
                    fast.gfx.dirty_consts &= !(vs_const_mask | ps_const_mask);
                    fast.gfx.dirty_tables &= !all_table_mask;

                    // Fast VB dirty-bitmask check
                    let p_slots = 0b11u32;
                    let need = if fast.vb_epoch != epoch {
                        fast.vb_epoch = epoch;
                        fast.vb_refreshed_mask = 0;
                        p_slots
                    } else {
                        p_slots & (!(fast.vb_refreshed_mask & fast.vb_bound_mask) | fast.vb_dirty)
                    };
                    if need != 0 {
                        let mut m = need;
                        while m != 0 {
                            let s = m.trailing_zeros() as usize;
                            let bit = 1u32 << s;
                            m &= m - 1;
                            fast.vb_views[s] = vbs[s];
                            fast.vb_bound_mask |= bit;
                            fast.vb_refreshed_mask |= bit;
                            fast.vb_dirty &= !bit;
                        }
                    }
                    fast_acc = fast_acc.wrapping_add(2 + fast.vb_views[0].BufferLocation);
                }
            }
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(black_box(fast_acc), black_box(legacy_acc), "benchmark result mismatch");

        // 2. PLACED_TEXTURES Mutex<BTreeMap> (2,048 entries, 128-tex hot set) vs 2-way 512-entry PlacedTexCache
        let mut map = BTreeMap::new();
        let mut tex_keys = Vec::with_capacity(2048);
        for i in 0..2048usize {
            let addr = 0x7_0000_0000 + (i as u64) * 0x40000;
            let mut desc = [0u32; 14];
            desc[0] = 3;
            desc[4] = 256 << (i % 4);
            desc[6] = 256 << ((i + 1) % 4);
            desc[8] = 71 + (i % 7) as u32;
            map.insert((addr, desc), 0x8000_0000 + i * 64);
            tex_keys.push((addr, desc));
        }
        let placed_mutex = Mutex::new(map);
        let t2 = Instant::now();
        let mut placed_old_acc = 0usize;
        for f in 0..40usize {
            for i in 0..30_000usize {
                let (addr, desc) = tex_keys[(f + i) & 127];
                let guard = placed_mutex.lock().unwrap();
                placed_old_acc = placed_old_acc.wrapping_add(*guard.get(&(addr, desc)).unwrap());
            }
        }
        let placed_old_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let mut cache = PlacedTexCache::default();
        let t3 = Instant::now();
        let mut placed_fast_acc = 0usize;
        for f in 0..40usize {
            for i in 0..30_000usize {
                let (addr, desc) = tex_keys[(f + i) & 127];
                let r = match cache.get(addr, &desc) {
                    Some(r) => r,
                    None => {
                        let guard = placed_mutex.lock().unwrap();
                        let r = *guard.get(&(addr, desc)).unwrap();
                        cache.insert(addr, desc, r);
                        r
                    }
                };
                placed_fast_acc = placed_fast_acc.wrapping_add(r);
            }
        }
        let placed_fast_ms = t3.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(black_box(placed_fast_acc), black_box(placed_old_acc));

        // 3. 12-worker contended PLACED_TEXTURES (real 12 victory-list-* workers contention!)
        let workers = 12usize;
        let per_worker = 10_000usize;
        let t4 = Instant::now();
        std::thread::scope(|s| {
            for w in 0..workers {
                let m = &placed_mutex;
                let keys = &tex_keys;
                s.spawn(move || {
                    let mut acc = 0usize;
                    for i in 0..per_worker {
                        let (addr, desc) = keys[(w * 13 + i) & 127];
                        let guard = m.lock().unwrap();
                        acc = acc.wrapping_add(*guard.get(&(addr, desc)).unwrap());
                    }
                    black_box(acc);
                });
            }
        });
        let placed_12w_old_ms = t4.elapsed().as_secs_f64() * 1000.0;

        let t5 = Instant::now();
        std::thread::scope(|s| {
            for w in 0..workers {
                let m = &placed_mutex;
                let keys = &tex_keys;
                s.spawn(move || {
                    let mut local = PlacedTexCache::default();
                    let mut acc = 0usize;
                    for i in 0..per_worker {
                        let (addr, desc) = keys[(w * 13 + i) & 127];
                        let r = match local.get(addr, &desc) {
                            Some(r) => r,
                            None => {
                                let guard = m.lock().unwrap();
                                let r = *guard.get(&(addr, desc)).unwrap();
                                local.insert(addr, desc, r);
                                r
                            }
                        };
                        acc = acc.wrapping_add(r);
                    }
                    black_box(acc);
                });
            }
        });
        let placed_12w_fast_ms = t5.elapsed().as_secs_f64() * 1000.0;

        let draw_speedup = legacy_ms / fast_ms.max(1e-6);
        let placed_speedup = placed_old_ms / placed_fast_ms.max(1e-6);
        let placed_12w_speedup = placed_12w_old_ms / placed_12w_fast_ms.max(1e-6);
        eprintln!(
            "BENCH pm4_fast draw_state (4500 draws/f x {FRAMES}f): legacy={:.3} ms/f ({:.1} ns/draw) fast={:.3} ms/f ({:.1} ns/draw) speedup={:.2}x",
            legacy_ms / FRAMES as f64,
            (legacy_ms * 1e6) / (FRAMES * DRAWS_PER_FRAME) as f64,
            fast_ms / FRAMES as f64,
            (fast_ms * 1e6) / (FRAMES * DRAWS_PER_FRAME) as f64,
            draw_speedup,
        );
        eprintln!(
            "BENCH pm4_fast placed_tex_1w (30k/f x 40f, 2048 map): legacy_btree_mutex={:.3} ms/f fast_2way_tls={:.3} ms/f speedup={:.2}x",
            placed_old_ms / 40.0,
            placed_fast_ms / 40.0,
            placed_speedup,
        );
        eprintln!(
            "BENCH pm4_fast placed_tex_12w (120k lookups, 12w): legacy_btree_mutex={:.3} ms fast_2way_tls={:.3} ms speedup={:.2}x",
            placed_12w_old_ms,
            placed_12w_fast_ms,
            placed_12w_speedup,
        );
        assert!(
            fast_ms < legacy_ms,
            "expected VICTORY_PM4_FAST draw state to beat legacy ({fast_ms:.2} ms vs {legacy_ms:.2} ms)"
        );
        assert!(
            placed_fast_ms < placed_old_ms,
            "expected 2-way PlacedTexCache to beat Mutex<BTreeMap> ({placed_fast_ms:.2} ms vs {placed_old_ms:.2} ms)"
        );
        assert!(
            placed_12w_fast_ms < placed_12w_old_ms,
            "expected 12w PlacedTexCache to beat contended Mutex<BTreeMap> ({placed_12w_fast_ms:.2} ms vs {placed_12w_old_ms:.2} ms)"
        );
    }

    #[test]
    fn clear_fresh_mru_invalidates_cached_cbv_tables() {
        let mut state = FastDrawState::default();
        let key = (0x4000u64, 8u32, 0xdead_beefu64, false);
        state.store_fresh_mru(FreshMruEntry {
            key,
            first: 64,
            epoch: 9,
            plan: 0x1234,
            tested_depth: 0,
            direct_len: 2,
            stores: false,
            marked: false,
            depth: true,
        });
        assert_eq!(state.lookup_fresh_mru(key, 9, 0x1234, 0, 2, false, false), Some((64, true)));
        state.clear_fresh_mru();
        assert_eq!(state.lookup_fresh_mru(key, 9, 0x1234, 0, 2, false, false), None);
    }
}
