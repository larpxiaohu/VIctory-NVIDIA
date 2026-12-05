//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{HeldView, VIEW_TAG, View, ViewRefs, view_at, view_held_at};
use crate::host::host;

mod keep_ref_local;
pub(crate) use keep_ref_local::{KeepRefScope, flush_local_scope, keep_ref_local_on};

pub(crate) static PINNED_UPLOADS: AtomicU64 = AtomicU64::new(0);

/// Bound dynamic raw views to their host buffer. Set VICTORY_RAW_VIEW_CLAMP=0
/// to use the requested range without querying the host width. From
/// fxceless/victory-fork pull request 1266 by lichenlang89 (dd5e8c9e), as
/// carried in CuteBooty/victory-8gb.
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    /// Whether `slot` is currently set (lock-free).
    #[inline]
    fn contains(&self, slot: u32) -> bool {
        let bit = 1u64 << (slot % 64);
        self.0
            .get(slot as usize / 64)
            .is_some_and(|bits| bits.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    /// Sets or clears `slot` (intended for bits mutated under an owning slot lock;
    /// skips atomic RMW when the bit already holds `present`).
    #[inline]
    fn set_bit(&self, slot: u32, present: bool) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1u64 << (slot % 64);
        let Some(bits) = self.0.get(slot as usize / 64) else {
            return;
        };
        let cur = bits.load(Acquire);
        if present {
            if cur & bit == 0 {
                bits.fetch_or(bit, AcqRel);
            }
        } else if cur & bit != 0 {
            bits.fetch_and(!bit, AcqRel);
        }
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All set slots, appended in ascending order into `out` (reusing its allocation).
    fn all_into(&self, out: &mut Vec<u32>) {
        out.clear();
        for (n, bits) in self.0.iter().enumerate() {
            let mut word = bits.load(std::sync::atomic::Ordering::Acquire);
            while word != 0 {
                out.push(n as u32 * 64 + word.trailing_zeros());
                word &= word - 1;
            }
        }
    }

    /// Set slots with `slot % parts == part`, appended in ascending order into
    /// `out`. Uses a 4-bit-per-word bitmask fast path when `parts == 16`
    /// (`HEAP_ROUND`), inspecting 16x fewer set bits with zero heap allocations.
    fn all_of_into(&self, part: u32, parts: u32, out: &mut Vec<u32>) {
        out.clear();
        if parts == 16 && part < 16 {
            let mask = 0x0001_0001_0001_0001u64 << part;
            for (n, bits) in self.0.iter().enumerate() {
                let mut word = bits.load(std::sync::atomic::Ordering::Acquire) & mask;
                while word != 0 {
                    out.push(n as u32 * 64 + word.trailing_zeros());
                    word &= word - 1;
                }
            }
            return;
        }
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), out, &|slot| slot % parts == part);
        }
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }

    /// All of them appended in ascending order into `out`, and none is left.
    fn take_into(&self, out: &mut Vec<u32>) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        out.clear();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                let mut word = bits.swap(0, AcqRel);
                while word != 0 {
                    out.push(n as u32 * 64 + word.trailing_zeros());
                    word &= word - 1;
                }
            }
        }
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: [const { Mutex::new(()) }; Self::LOCKS] }
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Locks stripe `stripe` directly; callers acquiring multiple stripes
    /// MUST do so in strictly ascending stripe index order.
    fn lock_stripe(&self, stripe: usize) -> std::sync::MutexGuard<'_, ()> {
        self.locks[stripe].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// [`Made::lock`] if no other thread holds it now; `None` if one does.
    fn try_lock(&self, index: u32) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.locks[index as usize % Self::LOCKS].try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) struct HostHeap {
    /// Identity of this host heap instance, checked by [`release`] so a stale
    /// list resetting after a title heap was replaced at the same address does
    /// not free slots belonging to the new heap.
    id: u64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// With `VICTORY_TEX_PUB_BATCH=1`: which pre-built neutral/null template
    /// descriptor title slot `index` currently holds while `made == 0`
    /// (`0`: none / custom view). Empty when the switch is off or for sampler heaps.
    template_state: Box<[std::sync::atomic::AtomicU8]>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// Lowest frame at which any entry in `waiting` becomes due
    /// (`written + COPIED_GRACE`, or `u64::MAX` when empty): avoids locking
    /// `waiting` on rounds before the next batch ages out.
    waiting_ready_frame: std::sync::atomic::AtomicU64,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// Lock-free mirror of `away.len()` so `texture_slot_here` skips the lock
    /// when no slots are currently tracked as away (`VICTORY_INDIRECT_HEAP_FAST=1`).
    away_len: std::sync::atomic::AtomicUsize,
    /// With [`gone_neutral_on`]: the slots [`HostHeap::texture_slot_gone`]
    /// gave up as streamed out, until their memory is noted as mapped again:
    /// then they go first in the queue ([`HostHeap::texture_slots_remapped`]).
    /// A leaf lock: taken under a slot's lock ([`Made`]) and with no other.
    gone_slots: Mutex<std::collections::HashSet<u32>>,
    /// Hardware ray tracing (`VICTORY_HW_RT=1`): title slots holding a
    /// ray-tracing acceleration-structure SRV, mapped to the console VA.
    tlas_slots: Mutex<std::collections::HashMap<u32, u64>>,
    has_tlas_slots: std::sync::atomic::AtomicBool,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Identity only, never dereferenced. Dynamic writers publish it under
    /// the owning slot's lock. Readers needing a reference still lock.
    dynamic_identity: Box<[std::sync::atomic::AtomicUsize]>,
    /// With `VICTORY_KEEP_REF_LOCAL=1`: lock-free raw pointer per dynamic slot
    /// (`index >= count`), replacing `kept[count..]` and `dynamic_identity`.
    dynamic_kept: Box<[std::sync::atomic::AtomicUsize]>,
    /// With `VICTORY_KEEP_REF_LOCAL=1`: 64-shard heap-wide refcount table
    /// holding at most one COM reference per distinct resource in dynamic slots.
    dynamic_refs: Option<std::sync::Arc<keep_ref_local::DynamicRefTable>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps with write marks (`crate::write_marks::marks_live`): the
    /// mark entry of each slot, written with its descriptor
    /// ([`HostHeap::copy_to`], [`HostHeap::copy_from`]).
    mark_views: Option<crate::write_marks::MarkViews>,
    /// Descriptors in the heap: the title's, the dynamic ones, then null (or
    /// the raw twins) up to the null slot shaders clamp to.
    size: u32,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: std::sync::RwLock<TextureQueue>,
    /// What `textures` holds, read without its lock ([`QueueMarks`]).
    marks: std::sync::Arc<QueueMarks>,
    /// Per-slot `(seq << 1) | keeps` generation bumped under `made.lock(index)`
    /// when `VICTORY_QUEUE_SNAPSHOT=1` (or a published [`QueueBatch`] is used),
    /// so deferred flushes drop superseded ops and stay linearizable with
    /// lock-free `marks` skips (ported from upstream `029e24a8b`, `qlfu`).
    slot_state: Box<[std::sync::atomic::AtomicU32]>,
    /// Capacity hints for [`Due`] (`again`, `fresh`, `checked`, `urgent`,
    /// `tabled`, `away`), pre-allocated before taking `textures`'s lock so
    /// steady-state passes avoid reallocs inside the critical section.
    due_hints: [std::sync::atomic::AtomicUsize; 6],
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
    /// With `VICTORY_REMAP_EVERY_HEAP=1` ([`remap_every_heap`]): the last
    /// entry of [`REMAP_HISTORY`] this heap's pass took; its lock also
    /// serialises this heap's passes over the history. Never locked when
    /// the switch is off (it stays 0).
    remap_cursor: Mutex<u64>,
    /// Last observed `STALE[2]` (dropped `REMAPPED` ranges) count so
    /// `texture_slots_remapped` can wake all dormant-away slots if the remap
    /// buffer ever overflows.
    last_remap_dropped: std::sync::atomic::AtomicU64,
    /// `VICTORY_ALIAS_CAST=1`: last observed `resource::alias_cast_gen()` for
    /// static slots (`0..count`).
    alias_cast_gen: std::sync::atomic::AtomicU64,
    /// `VICTORY_ALIAS_CAST=1`: static slot indices (`0..count`) mirrored from
    /// placed `R9G9B9E5` textures, invalidated when `alias_cast_gen` advances.
    alias_cast_slots: Mutex<Vec<u32>>,
    /// Cached `VICTORY_DESC_SLOT_FAST=1` flag at heap creation.
    desc_fast: bool,
    /// With `VICTORY_DESC_SLOT_FAST=1`: 64-shard cache-line-padded ingress
    /// absorbing `WRITE`, `TABLE`, and `STALE` queue mutations off the global
    /// `self.textures` lock (`None` when unset or for sampler heaps).
    ingress: Option<Box<QueueIngress>>,
    /// With `VICTORY_DESC_SLOT_FAST=1`: lock-free bitmap mirroring whether
    /// title slot `index < count` currently holds `Some(_)` in `self.kept`.
    kept_bits: Option<Slots>,
    /// With `VICTORY_DESC_DEFER_CLEAR=1`: per-slot clear generation updated
    /// under `self.made.lock(index)`. Odd = a deferred clear for this exact
    /// generation is pending; even = no deferred clear pending.
    clear_epoch: Box<[std::sync::atomic::AtomicU32]>,
    /// Per-heap monotonic queue of deferred live descriptor clears
    /// (`VICTORY_DESC_DEFER_CLEAR=1`), avoiding global mutex + `HashSet` churn.
    deferred_clears: Mutex<DeferredClearQueue>,
    /// Earliest `after` submission in `deferred_clears` (`u64::MAX` when empty):
    /// lets `drain_deferred_clears` exit in one atomic load when nothing is ready.
    deferred_clear_min_after: std::sync::atomic::AtomicU64,
}

impl Drop for HostHeap {
    fn drop(&mut self) {}
}

/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=1`;
/// off by default: its lock is taken for every write, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7 (on by default there).
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (their run city4, timeline
/// 113). What is done is the same: forgetting a slot that is not there does
/// nothing.
fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_some_and(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

/// Moves every `(after, start)` in `after` whose submission `after <= finished`
/// into `now` and returns the deduplicated set of texture start addresses ready
/// for slot remake.
fn take_ready_reshown_from(after: &mut Vec<(u64, u64)>, now: &mut Vec<u64>, finished: u64) -> Vec<u64> {
    if !after.is_empty() {
        after.retain(|&(at, start)| {
            if at <= finished {
                now.push(start);
            }
            at > finished
        });
    }
    let mut starts = std::mem::take(now);
    starts.sort_unstable();
    starts.dedup();
    starts
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
#[derive(Clone, Copy)]
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER=1`; off: at once, as before). Also an A/B switch
/// in diag builds (`VICTORY_AB`).
///
/// Ported from Belobug/VIctory-Belobug-AMD 4cd2d13 and 91018a5, where it is
/// on by default: [`show_after`] leaves out slots made "at once" from a
/// draw's table, the texture pass's paths that are no upload of theirs, and
/// the heap's own look at buffer views; that fork's device losses with the
/// texture pool (steps-ab2, start-3, a user's play-1125-2107 without ray
/// tracing) were all page faults at the first byte of a texture in a block
/// made that millisecond, its slot changed "at once" while lists sent before
/// read that slot by index. `HostHeap::mirror` then holds such a slot on what
/// it showed (or the neutral texture) and flips it when every submission
/// begun before the texture was made has finished.
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_some_and(|v| v == "1"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record. (A slot
/// held back is held once, not again at each draw that reads it.)
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run (`crate::pool::begun_before`). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// Whether destructive live bindless descriptor clears (`make_null` in
/// `mirror_inner` and `unmake_stale`) are deferred until all GPU submissions
/// begun so far have finished (`VICTORY_DESC_DEFER_CLEAR=1`; off by default).
///
/// With `VICTORY_SUBMIT_SPLIT=1` and `VICTORY_FLIGHT_PACE=1` (up to 512 lists
/// / ~2.4 frames in flight), the title CPU clears or reuses bindless slots
/// for frame F+1 while frame F's draws are still queued or running on the GPU.
/// Deferring the descriptor clear until `FINISHED >= STARTED` keeps the valid
/// descriptor (whose `ID3D12Resource` is already fence-retired) live for
/// in-flight draws at zero extra VRAM or frame-time cost.
pub(crate) fn desc_defer_clear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::flicker_diag::parse_rt_default_flag(
            std::env::var("VICTORY_DESC_DEFER_CLEAR").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// Counters for `VICTORY_DESC_DEFER_CLEAR=1`:
/// `[0]` deferred `make_null`, `[1]` deferred `unmake_stale`,
/// `[2]` applied `make_null`, `[3]` applied `unmake_stale`,
/// `[4]` superseded before completion.
pub(crate) static DEFER_CLEAR_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeferredClear {
    after: u64,
    index: u32,
    handle: u64,
    expected_key: u64,
    epoch: u32,
    stale_unmake: bool,
}

#[derive(Default)]
struct DeferredClearQueue {
    items: std::collections::VecDeque<DeferredClear>,
}

impl DeferredClearQueue {
    fn push(&mut self, mut item: DeferredClear) -> u64 {
        if let Some(last) = self.items.back()
            && last.after > item.after
        {
            item.after = last.after;
        }
        self.items.push_back(item);
        self.min_after()
    }

    fn take_ready_into(&mut self, finished: u64, out: &mut Vec<DeferredClear>) -> u64 {
        while self.items.front().is_some_and(|item| item.after <= finished) {
            if let Some(item) = self.items.pop_front() {
                out.push(item);
            }
        }
        self.min_after()
    }

    #[cfg(test)]
    fn take_ready(&mut self, finished: u64) -> Vec<DeferredClear> {
        let mut ready = Vec::new();
        self.take_ready_into(finished, &mut ready);
        ready
    }

    fn min_after(&self) -> u64 {
        self.items.front().map_or(u64::MAX, |item| item.after)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.items.len()
    }
}

/// Parses `VICTORY_NEUTRAL_ALPHA` (`0..=255`; unset = `128` = `0x80`).
/// Setting `127` (`0x7F`) discards alpha-tested foliage/fence cutouts instead
/// of rendering solid grey sheets while streaming (after FoxHound `710c7f3` /
/// `8e6b4c2`, `readmet3xt-lab`, after Belobug `803a301c` by `eikkapine`,
/// GPL-3.0-or-later).
fn parse_neutral_alpha(raw: Option<&str>) -> u8 {
    raw.and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0x80)
}

/// The kinds of texture a gray stand-in is made for, in the place of one
/// that is not there yet ([`neutral_of`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Neutral {
    /// 1x1, for 2D views and arrays.
    Flat,
    /// 1 texel wide, for 1D views and arrays.
    Line,
    /// 1x1x1, for 3D views.
    Volume,
    /// 1x1 with six faces, for cube views and cube arrays.
    Cube,
}

/// Whether 1D, 3D and cube views (and their arrays) get a gray stand-in of
/// their kind too, not a null view (`VICTORY_NEUTRAL_ALL_KINDS=1`; off by
/// default: only 2D views and 2D arrays, as before). Port of the
/// `VICTORY_NEUTRAL_ALL_KINDS` half of FoxHound `f50668f` (`readmet3xt-lab`,
/// after upstream `b4c33f1b` by `mikey`), plus the integer-format guard of
/// `8e6b4c2` so UINT, SINT and stencil views keep a typed null view instead of
/// reading an `R8G8B8A8_UNORM` stand-in as integers.
pub(crate) fn neutral_all_kinds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NEUTRAL_ALL_KINDS").is_some_and(|v| v == "1"))
}

/// Since the start: slots shown a gray stand-in by [`neutral_for`], by kind
/// ([`Neutral`]: 2D, 1D, 3D, cube).
pub(crate) static NEUTRAL_KINDS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A 1x1 gray 2D texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    neutral_of(Neutral::Flat)
}

/// The gray stand-in texture of `kind`, made once: 0x80 RGB, configurable alpha.
fn neutral_of(kind: Neutral) -> Option<&'static ID3D12Resource> {
    static TEXTURES: [std::sync::OnceLock<Option<ID3D12Resource>>; 4] =
        [const { std::sync::OnceLock::new() }; 4];
    TEXTURES[kind as usize].get_or_init(|| make_neutral(kind)).as_ref()
}

/// Makes the gray stand-in of `kind` ([`neutral_of`]): one level of
/// `R8G8B8A8_UNORM`, every face of a cube filled.
fn make_neutral(kind: Neutral) -> Option<ID3D12Resource> {
    let (dimension, depth_or_array) = match kind {
        Neutral::Flat => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1u16),
        Neutral::Line => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
        Neutral::Volume => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
        Neutral::Cube => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
    };
    let host = host()?;
    let device = &host.device;
    let (from, data) = host.upload_buffer(256)?;
    let alpha = parse_neutral_alpha(std::env::var("VICTORY_NEUTRAL_ALPHA").ok().as_deref());
    // SAFETY: the buffer's mapping; plain creation and recording,
    // waited for before what it names goes.
    unsafe {
        if alpha == 0x80 {
            std::ptr::write_bytes(data, 0x80, 256);
        } else {
            for pixel in std::slice::from_raw_parts_mut(data, 256).chunks_exact_mut(4) {
                pixel.copy_from_slice(&[0x80, 0x80, 0x80, alpha]);
            }
        }
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: dimension,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: depth_or_array,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Width: 1,
                Height: 1,
                Depth: 1,
                RowPitch: 256,
            },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        // Every face of a cube from the same texel (a volume: its one slice).
        let subresources = if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(depth_or_array) };
        for sub in 0..subresources {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&made),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let event = windows::core::Owned::new(windows::Win32::System::Threading::CreateEventW(None, false, false, None).ok()?);
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        crate::host::wait_or_poll_host_fence(&fence, 1, *event, "initializing the neutral texture");
        if kind != Neutral::Flat {
            tracing::info!("textures: gray stand-in made for {kind:?} views (VICTORY_NEUTRAL_ALL_KINDS=1)");
        }
        Some(made)
    }
}

/// Whether DXGI format `format` (after [`crate::resource::pc_format`]) is read
/// as integers: UINT, SINT, and stencil-plane views. An integer read of our
/// `R8G8B8A8_UNORM` stand-in is undefined (returns float bit-patterns), so
/// those views take a typed null view instead when [`neutral_all_kinds`] is on.
fn integer_format(format: u32) -> bool {
    matches!(
        format,
        3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 22 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 47 | 50 | 52 | 57 | 59 | 62 | 64
    )
}

/// Chooses the gray stand-in kind and SRV description for `view` given
/// `all_kinds` (`VICTORY_NEUTRAL_ALL_KINDS=1`), or `None` when the slot must
/// take a typed null view ([`null_for`]).
fn neutral_choice(view: &View, all_kinds: bool) -> Option<(Neutral, D3D12_SHADER_RESOURCE_VIEW_DESC)> {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1D_ARRAY: u32 = 3;
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    const TEXTURE3D: u32 = 8;
    const TEXTURECUBE: u32 = 9;
    const TEXTURECUBE_ARRAY: u32 = 10;
    let (dimension, format) = match view {
        View::Shader(_, Some(desc)) => (desc[1], desc[0]),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            (desc[1], if desc[0] != 0 { desc[0] } else { resource[8] })
        }
        _ => return None,
    };
    if all_kinds && integer_format(crate::resource::pc_format(format)) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(format, "a view read as integers gets a null view, not the gray stand-in (said once)");
        });
        return None;
    }
    let srv = |dimension, anonymous| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: anonymous,
    };
    let chosen = match dimension {
        TEXTURE2D => (
            Neutral::Flat,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE2D_ARRAY => (
            Neutral::Flat,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE1D if all_kinds => (
            Neutral::Line,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE1D_ARRAY if all_kinds => (
            Neutral::Line,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE3D if all_kinds => (
            Neutral::Volume,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURECUBE if all_kinds => (
            Neutral::Cube,
            srv(
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURECUBE_ARRAY if all_kinds => (
            Neutral::Cube,
            srv(
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() },
                },
            ),
        ),
        _ => return None,
    };
    Some(chosen)
}

/// Makes the descriptor of a gray stand-in ([`neutral_of`]) for a slot of
/// `view` at `at`, if the view is a 2D texture's or an array's (with
/// [`neutral_all_kinds`] also a 1D, 3D or cube texture's, of a stand-in of
/// that kind, excluding integer views); else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    if keep_shown_safe() {
        let format = match view {
            View::Shader(_, Some(desc)) => desc[0],
            View::Placed(false, resource, desc) if resource[0] != 1 => {
                if desc[0] != 0 { desc[0] } else { resource[8] }
            }
            _ => 0,
        };
        if integer_format(crate::resource::pc_format(format)) {
            null_for(view, at);
            return None;
        }
    }
    neutral_for_with(view, at, neutral_all_kinds())
}

fn neutral_for_with(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, all_kinds: bool) -> Option<ID3D12Resource> {
    let Some((kind, desc)) = neutral_choice(view, all_kinds) else {
        null_for(view, at);
        return None;
    };
    let (Some(texture), Some(host)) = (neutral_of(kind), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture of the view's kind.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    NEUTRAL_KINDS[kind as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Descriptor slots `(heap, index, handle, key)` whose copy-queue ahead upload
/// aborted (`VICTORY_VRAM_TIGHT=1` copy error or incomplete refresh) and must
/// be re-queued on their owning [`HostHeap`] instead of remaining stuck on
/// `neutral()` forever.
static ABORTED_AHEAD: Mutex<Vec<(usize, u32, u64, u64)>> = Mutex::new(Vec::new());
static ABORTED_AHEAD_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn queue_aborted_ahead(heap: usize, index: u32, handle: u64, key: u64) {
    let mut aborted = ABORTED_AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    aborted.push((heap, index, handle, key));
    ABORTED_AHEAD_COUNT.store(aborted.len(), Ordering::Release);
}

fn register_ahead_flip(job: &crate::texture::ahead::Job, flip: Flip) {
    let (heap, index, handle, key) = (flip.heap, flip.index, flip.handle, flip.key);
    job.then_or_abort(
        move || FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip),
        move || queue_aborted_ahead(heap, index, handle, key),
    );
}

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    pub(crate) origin: (usize, u64),
    flip: Flip,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Whether texture slot publishing uses batched `CopyDescriptors` runs,
/// pre-built neutral/null template descriptors with reuse, per-thread SRV
/// caching, batched deferred list flips, and restored `quick` mirror keys
/// (`VICTORY_TEX_PUB_BATCH=1`; off by default).
pub(crate) fn tex_pub_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_PUB_BATCH").is_some_and(|v| v == "1"))
}

/// Counters for `VICTORY_TEX_PUB_BATCH=1`: [srv_cache_hits, srv_cache_misses,
/// template_reused, copy_batches, copy_slots_batched].
pub(crate) static TEX_PUB_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// High bit set on [`PendingListFlip::id`] for items drained from a
/// [`PendingFlipBatch`] so [`HostHeap::restore_pending_list_flip`] returns
/// them to their originating batch rather than the unbatched list.
const PENDING_BATCH_FLAG: u64 = 1u64 << 63;

struct PendingFlipBatch {
    origin: (usize, u64),
    heap: usize,
    flips: Vec<Flip>,
}

static PENDING_LIST_FLIP_BATCHES: Mutex<std::collections::BTreeMap<u64, PendingFlipBatch>> =
    Mutex::new(std::collections::BTreeMap::new());
static PENDING_BATCH_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_flip_batch(id: u64) -> Option<Vec<Flip>> {
    if PENDING_BATCH_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut batches = PENDING_LIST_FLIP_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    let batch = batches.remove(&id)?;
    PENDING_BATCH_COUNT.store(batches.len(), Ordering::Release);
    Some(batch.flips)
}

fn remove_pending_flip_batch(id: u64) {
    let _ = take_pending_flip_batch(id);
}

// Pre-built template descriptor IDs (`0` = none / custom descriptor).
const TID_NONE: u8 = 0;
const TID_NEUTRAL_2D: u8 = 1;
const TID_NEUTRAL_2D_ARRAY: u8 = 2;
const TID_NULL_2D: u8 = 3;
const TID_NULL_BUF: u8 = 4;
const TID_NULL_CBV: u8 = 5;
const TID_NULL_LIKE_BASE: u8 = 6; // 6..=14 for texture view dims 2..=10
const TID_NULL_UAV_BUF: u8 = 15;
const TID_NULL_UAV_2D: u8 = 16;
const TID_NULL_UAV_1D: u8 = 17;
const TID_NULL_UAV_1D_ARRAY: u8 = 18;
const TID_NULL_UAV_2D_ARRAY: u8 = 19;
const TID_NULL_UAV_3D: u8 = 20;
const TEMPLATE_COUNT: u32 = 20;

/// Static CPU-only descriptor heap holding pre-created neutral and null
/// descriptors so `show_later`, `unmake`, `make_null`, and stand-in paths
/// copy from pre-built templates without calling `CreateShaderResourceView`
/// per slot.
struct TemplateDescriptors {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    has_neutral: bool,
}

// SAFETY: non-shader-visible descriptor heap populated once and read-only thereafter.
unsafe impl Send for TemplateDescriptors {}
// SAFETY: as above.
unsafe impl Sync for TemplateDescriptors {}

impl TemplateDescriptors {
    fn handle(&self, tid: u8) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!((1..=TEMPLATE_COUNT as u8).contains(&tid));
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + usize::from(tid - 1) * self.step,
        }
    }
}

fn templates() -> Option<&'static TemplateDescriptors> {
    static TEMPLATES: std::sync::OnceLock<Option<TemplateDescriptors>> = std::sync::OnceLock::new();
    TEMPLATES
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            // SAFETY: plain non-shader-visible heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: TEMPLATE_COUNT,
                        ..Default::default()
                    })
                    .ok()?
            };
            // SAFETY: live heap and device queries.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                )
            };
            let at = |tid: u8| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start + usize::from(tid - 1) * step,
            };
            let neutral_tex = neutral();
            let has_neutral = neutral_tex.is_some();
            if let Some(tex) = neutral_tex {
                let d2 = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                let d2a = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                    },
                };
                // SAFETY: live neutral texture and dedicated template slots.
                unsafe {
                    device.CreateShaderResourceView(tex, Some(&d2), at(TID_NEUTRAL_2D));
                    device.CreateShaderResourceView(tex, Some(&d2a), at(TID_NEUTRAL_2D_ARRAY));
                }
            } else {
                let mut w2 = [0u32; 10];
                w2[1] = 4;
                null_like(&w2, at(TID_NEUTRAL_2D));
                let mut w2a = [0u32; 10];
                w2a[1] = 5;
                null_like(&w2a, at(TID_NEUTRAL_2D_ARRAY));
            }
            null_view(at(TID_NULL_2D));
            null_buffer_view(at(TID_NULL_BUF));
            let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: zero-location CBV in dedicated template slot.
            unsafe { device.CreateConstantBufferView(Some(&null_cbv), at(TID_NULL_CBV)) };
            for dim in 2u32..=10 {
                let mut words = [0u32; 10];
                words[1] = dim;
                null_like(&words, at(TID_NULL_LIKE_BASE + (dim - 2) as u8));
            }
            let uav_buf = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            // SAFETY: null-resource UAVs in dedicated template slots.
            unsafe {
                device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&uav_buf), at(TID_NULL_UAV_BUF));
                for (tid, dim) in [
                    (TID_NULL_UAV_2D, Some(D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32)),
                    (TID_NULL_UAV_1D, Some(D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32)),
                    (TID_NULL_UAV_1D_ARRAY, Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32)),
                    (TID_NULL_UAV_2D_ARRAY, Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32)),
                    (TID_NULL_UAV_3D, Some(D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32)),
                ] {
                    let desc = null_uav_desc(dim);
                    device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at(tid));
                }
            }
            Some(TemplateDescriptors { _heap: heap, start, step, has_neutral })
        })
        .as_ref()
}

fn null_template_id(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return TID_NULL_BUF;
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return TID_NULL_BUF,
        View::Shader(_, Some(desc)) => {
            return if (2..=10).contains(&desc[1]) {
                TID_NULL_LIKE_BASE + (desc[1] - 2) as u8
            } else {
                TID_NULL_2D
            };
        }
        View::Placed(false, _, desc) => {
            return if (2..=10).contains(&desc[1]) {
                TID_NULL_LIKE_BASE + (desc[1] - 2) as u8
            } else {
                TID_NULL_2D
            };
        }
        View::Constant(..) => return TID_NULL_CBV,
        _ => return TID_NULL_2D,
    };
    if buffer {
        return TID_NULL_UAV_BUF;
    }
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => TID_NULL_UAV_1D,
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => TID_NULL_UAV_1D_ARRAY,
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => TID_NULL_UAV_2D_ARRAY,
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => TID_NULL_UAV_3D,
        _ => TID_NULL_UAV_2D,
    }
}

fn neutral_template_id(view: &View) -> u8 {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let (dimension, format) = match view {
        View::Shader(_, Some(desc)) => (desc[1], desc[0]),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            (desc[1], if desc[0] != 0 { desc[0] } else { resource[8] })
        }
        _ => (0, 0),
    };
    if keep_shown_safe() && integer_format(crate::resource::pc_format(format)) {
        return null_template_id(view);
    }
    match dimension {
        TEXTURE2D => TID_NEUTRAL_2D,
        TEXTURE2D_ARRAY => TID_NEUTRAL_2D_ARRAY,
        _ => null_template_id(view),
    }
}

fn template_kept(tid: u8, has_neutral: bool) -> Option<&'static ID3D12Resource> {
    if has_neutral && matches!(tid, TID_NEUTRAL_2D | TID_NEUTRAL_2D_ARRAY) {
        neutral()
    } else {
        None
    }
}

/// Copies `dsts.len()` descriptors into the shader-visible heap in one
/// `CopyDescriptorsSimple` (single slot or contiguous run) or `CopyDescriptors`
/// call, without touching `TEX_PUB_STATS`.
fn copy_descriptors_batch_raw(
    device: &ID3D12Device,
    dsts: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    srcs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    step: usize,
) {
    let n = dsts.len();
    debug_assert_eq!(n, srcs.len());
    if n == 0 {
        return;
    }
    let contiguous = |handles: &[D3D12_CPU_DESCRIPTOR_HANDLE]| -> bool {
        let base = handles[0].ptr;
        handles.iter().enumerate().all(|(i, h)| h.ptr == base + i * step)
    };
    // SAFETY: caller holds Made stripe locks for all destination slots and all
    // source handles live in non-shader-visible CPU heaps valid for this call.
    unsafe {
        if n == 1 {
            device.CopyDescriptorsSimple(1, dsts[0], srcs[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        } else if contiguous(dsts) && contiguous(srcs) {
            device.CopyDescriptorsSimple(n as u32, dsts[0], srcs[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        } else {
            device.CopyDescriptors(
                n as u32,
                dsts.as_ptr(),
                None,
                n as u32,
                srcs.as_ptr(),
                None,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }
}

/// Copies `dsts.len()` descriptors into the shader-visible heap in one
/// `CopyDescriptorsSimple` (single slot or contiguous run) or `CopyDescriptors`
/// call.
fn copy_descriptors_batch(
    device: &ID3D12Device,
    dsts: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    srcs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    step: usize,
) {
    let n = dsts.len();
    if n == 0 {
        return;
    }
    TEX_PUB_STATS[3].fetch_add(1, Ordering::Relaxed);
    TEX_PUB_STATS[4].fetch_add(n as u64, Ordering::Relaxed);
    copy_descriptors_batch_raw(device, dsts, srcs, step);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SrvCacheKey {
    serial: u64,
    desc: Option<[u32; 10]>,
    first_shown: u32,
    pressure_copy: bool,
}

/// Per-thread CPU descriptor cache for host texture SRVs, plus a 128-slot
/// staging tail for non-cached views during a batched publish.
///
/// Keyed by monotonic `HostTexture::serial` + raw descriptor words +
/// `first_shown` + `pressure_copy`: holds no strong `ID3D12Resource` refs
/// (zero VRAM retention), cannot suffer ABA pointer reuse, and pins slots
/// touched in the current `batch_gen` so a batch's source handles are never
/// evicted before its `CopyDescriptors` flush runs.
struct TextureSrvCache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    ring_keys: Vec<Option<SrvCacheKey>>,
    slot_gen: Vec<u64>,
    map: std::collections::HashMap<SrvCacheKey, u32>,
    next: usize,
    batch_gen: u64,
    stage_used: u32,
}

impl TextureSrvCache {
    const SLOTS: usize = 4096;
    const STAGE_SLOTS: u32 = 128;

    fn new() -> Option<Self> {
        let host = host()?;
        let device = &host.device;
        // SAFETY: plain non-shader-visible heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS as u32 + Self::STAGE_SLOTS,
                    ..Default::default()
                })
                .ok()?
        };
        // SAFETY: live heap and device queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        Some(Self {
            _heap: heap,
            start,
            step,
            ring_keys: vec![None; Self::SLOTS],
            slot_gen: vec![0; Self::SLOTS],
            map: std::collections::HashMap::with_capacity(512),
            next: 0,
            batch_gen: 0,
            stage_used: 0,
        })
    }

    fn handle(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }

    fn begin_batch(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1).max(1);
        self.stage_used = 0;
    }

    fn get_or_make_texture_srv(
        &mut self,
        resource: crate::object::This,
        desc_words: Option<&[u32; 10]>,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> {
        if crate::resource::alias_cast_on() && crate::resource::is_r9g9b9e5_placed(resource) {
            LAST_MADE_R9G9B9E5_PLACED.set(true);
            let allow_cast = ALLOW_ALIAS_CAST.with(|c| c.get());
            if allow_cast
                && let Some((held_src, src_copy)) = crate::resource::alias_cast_source(resource)
                && let Some(host) = host()
                && let Some(cached) = get_or_make_alias_cast_srv(
                    &host.device,
                    src_copy.serial,
                    &src_copy.texture,
                    desc_words,
                )
            {
                crate::resource::note_alias_cast_bound(resource, held_src.get());
                return Some((cached, src_copy.texture.clone()));
            }
            if allow_cast {
                crate::resource::note_alias_cast_bound(resource, std::ptr::null_mut());
            }
        }
        let copy = crate::resource::host_copy(resource)?;
        let first_shown = if copy.tiled.is_some() {
            crate::resource::first_shown(resource).unwrap_or(0)
        } else {
            0
        };
        let pressure_copy =
            copy.base > 0 && desc_words.is_some() && copy.pressure_copy.load(Ordering::Relaxed);
        let key = SrvCacheKey {
            serial: copy.serial,
            desc: desc_words.copied(),
            first_shown,
            pressure_copy,
        };
        if let Some(&slot) = self.map.get(&key) {
            self.slot_gen[slot as usize] = self.batch_gen;
            TEX_PUB_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Some((self.handle(slot), copy.texture.clone()));
        }
        let resolved = resolve_texture_srv_desc(resource, &copy, desc_words, first_shown, pressure_copy)?;
        let device = &host()?.device;
        let mut slot = self.next;
        for _ in 0..Self::SLOTS {
            if self.slot_gen[slot] != self.batch_gen {
                break;
            }
            slot = (slot + 1) % Self::SLOTS;
        }
        self.next = (slot + 1) % Self::SLOTS;
        if let Some(old) = self.ring_keys[slot].take() {
            self.map.remove(&old);
        }
        let at = self.handle(slot as u32);
        // SAFETY: live host texture and dedicated non-shader-visible cache slot.
        unsafe {
            device.CreateShaderResourceView(
                &copy.texture,
                resolved.as_ref().map(std::ptr::from_ref),
                at,
            );
        }
        self.ring_keys[slot] = Some(key);
        self.slot_gen[slot] = self.batch_gen;
        self.map.insert(key, slot as u32);
        TEX_PUB_STATS[1].fetch_add(1, Ordering::Relaxed);
        Some((at, copy.texture.clone()))
    }

    fn stage_make(
        &mut self,
        view: &View,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>, [u32; 2])> {
        // Fast path for texture views (placed textures and shader texture views).
        match view {
            View::Placed(false, resource, _) if resource[0] != 1 => {
                if let Some(View::Shader(tex_res, desc)) = placed_texture_cached(view)
                    && let Some((handle, tex)) =
                        self.get_or_make_texture_srv(tex_res as crate::object::This, desc.as_ref())
                {
                    return Some((handle, Some(tex), victory_shader::emit::MARK_SINK_ENTRY));
                }
                return None;
            }
            View::Shader(r, desc) => {
                let res = *r as crate::object::This;
                if let Some((handle, tex)) = self.get_or_make_texture_srv(res, desc.as_ref()) {
                    return Some((handle, Some(tex), victory_shader::emit::MARK_SINK_ENTRY));
                }
                if crate::resource::buffer_bytes(res).is_none() {
                    return None;
                }
            }
            _ => {}
        }
        if self.stage_used >= Self::STAGE_SLOTS {
            return None;
        }
        let at = self.handle(Self::SLOTS as u32 + self.stage_used);
        let kept = make(view, at)?;
        self.stage_used += 1;
        Some((at, kept, made_entries()[0]))
    }
}

thread_local! {
    static TEX_SRV_CACHE: std::cell::RefCell<Option<TextureSrvCache>> = const { std::cell::RefCell::new(None) };
    static PLACED_TEX_CACHE: std::cell::RefCell<std::collections::HashMap<(u64, [u32; 14]), usize>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn with_srv_cache<R>(f: impl FnOnce(&mut TextureSrvCache) -> R) -> Option<R> {
    TEX_SRV_CACHE
        .try_with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                *slot = TextureSrvCache::new();
            }
            slot.as_mut().map(f)
        })
        .ok()
        .flatten()
}

/// Thread-local cached lookup of immortal `PLACED_TEXTURES` entries used when
/// `VICTORY_TEX_PUB_BATCH=1` is active.
pub(crate) fn placed_texture_cached(view: &View) -> Option<View> {
    if !tex_pub_batch() {
        return placed_texture(view);
    }
    #[cfg(feature = "diagnostics")]
    {
        return placed_texture(view);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        const BUFFER: u32 = 1;
        const MAX_CACHED: usize = 4096;
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        if resource[0] == BUFFER {
            return None;
        }
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        static FILLER_KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mut key = *resource;
        if !*FILLER_KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
            key[1] = 0;
            key[13] = 0;
        }
        let cached = PLACED_TEX_CACHE
            .try_with(|cell| cell.borrow().get(&(address, key)).copied())
            .ok()
            .flatten();
        let texture = match cached {
            Some(r) => r as crate::object::This,
            None => {
                let r = crate::resource::texture_at(address, resource)?;
                let _ = PLACED_TEX_CACHE.try_with(|cell| {
                    let mut map = cell.borrow_mut();
                    if map.len() >= MAX_CACHED {
                        map.clear();
                    }
                    map.insert((address, key), r as usize);
                });
                r
            }
        };
        crate::resource::want_level(texture, crate::resource::first_mip(desc));
        Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
    }
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));
static SHORT_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SHORT_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    SHORT_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
        SHORT_PENDING.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Placed textures (by the start of their memory) whose refresh failed to read
/// or detile any bytes (e.g. `VICTORY_TEXTURE_NO_WAIT=1` during a remap with
/// `TEXTURE_FILL=0`, `fill()` reading 0 bytes, or transient upload-buffer OOM),
/// queued for retry on the next texture pass so `Recheck` never retires them as
/// permanently blank/empty.
static INCOMPLETE: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));
static INCOMPLETE_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const INCOMPLETE_IN_A_ROW: u32 = 32;

/// The placed texture at `start` had an incomplete refresh (0 bytes read or
/// transient detile failure) and skipped uploading zeros: retry its slots on
/// the next texture pass.
pub(crate) fn read_incomplete(start: u64) {
    if start == 0 {
        return;
    }
    let mut incomplete = INCOMPLETE.lock().unwrap_or_else(|e| e.into_inner());
    let times = incomplete.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= INCOMPLETE_IN_A_ROW {
        incomplete.0.insert(start);
        INCOMPLETE_PENDING.store(true, Ordering::Release);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    if crate::heap_marks::indirect_heap_fast()
        && !SHORT_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
        if short.1.is_empty() {
            SHORT_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    drop(short);
    let mut incomplete = INCOMPLETE.lock().unwrap_or_else(|e| e.into_inner());
    if !incomplete.1.is_empty() {
        incomplete.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: FastMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: FastMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: FastMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    /// A texture shorter than [`HEAD`] has no head past its end
    /// ([`heads_meet`]): the next one may start right after it. A view
    /// at address 0 describes no memory and is not looked at.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

/// Whether one of two spans starts inside the other's head: its first
/// [`HEAD`] bytes, or all of it where it is shorter than that. The title
/// packs its smallest textures back to back (colour tables of 256 bytes,
/// sixteen to a 4 KiB block): they start well within [`HEAD`] of one
/// another and share no byte.
fn heads_meet(a: u64, a_end: u64, b: u64, b_end: u64) -> bool {
    let (low, low_end, high) = if a <= b { (a, a_end, b) } else { (b, b_end, a) };
    high < low.saturating_add(HEAD.min(low_end.saturating_sub(low)))
}

/// Transitions reported by [`Spans::note_with_changes`] when
/// `VICTORY_VEHICLE_STREAM_SAFE=1` tracks placed-texture liveness.
struct SpanChanges {
    stale_slots: Vec<u32>,
    left_starts: Vec<u64>,
    entered_start: Option<u64>,
}

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    #[cfg_attr(not(test), allow(dead_code))]
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        self.note_with_changes(index, start, end, newer, false).stale_slots
    }

    /// As [`Spans::note`], also reporting start addresses that transitioned
    /// `1 -> 0` (`left_starts`) or `0 -> 1` (`entered_start`) in this heap
    /// when `track_live` is true (`VICTORY_VEHICLE_STREAM_SAFE=1`).
    fn note_with_changes(
        &mut self,
        index: u32,
        start: u64,
        end: u64,
        newer: bool,
        track_live: bool,
    ) -> SpanChanges {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return SpanChanges {
                stale_slots: Vec::new(),
                left_starts: Vec::new(),
                entered_start: None,
            };
        }
        let forgotten = self.forget(index);
        let mut left_starts = Vec::new();
        // A view at address 0 describes no memory (the title writes views of
        // nothing, each with its own size): nothing can be there with it,
        // and it takes no other view's place.
        if end <= start || start == 0 {
            if track_live
                && let Some(old) = forgotten
            {
                left_starts.push(old);
            }
            return SpanChanges {
                stale_slots: Vec::new(),
                left_starts,
                entered_start: None,
            };
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .filter(|&(&at, span)| heads_meet(at, span.0, start, end))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                if track_live
                    && let Some(old) = forgotten
                {
                    left_starts.push(old);
                }
                return SpanChanges {
                    stale_slots: stale,
                    left_starts,
                    entered_start: None,
                };
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                if track_live && at != start {
                    left_starts.push(at);
                }
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        let was_present = self.by_start.contains_key(&start);
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        let entered_start = if track_live {
            if let Some(old) = forgotten
                && old != start
                && !left_starts.contains(&old)
            {
                left_starts.push(old);
            }
            left_starts.retain(|&s| s != start);
            (!was_present && forgotten != Some(start)).then_some(start)
        } else {
            None
        };
        SpanChanges {
            stale_slots: stale,
            left_starts,
            entered_start,
        }
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more. Returns `Some(start)`
    /// if `index` was the last slot in this heap viewing `start`.
    fn forget(&mut self, index: u32) -> Option<u64> {
        self.first.remove(&index);
        let start = self.by_slot.remove(&index)?;
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
                return Some(start);
            }
        }
        None
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        let mut out = Vec::new();
        self.slots_in_into(start, end, &mut out);
        out
    }

    /// Zero-alloc variant of [`Spans::slots_in`] appending directly into `out`.
    fn slots_in_into(&self, start: u64, end: u64, out: &mut Vec<u32>) {
        if let Some((_, span)) = self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start) {
            for &slot in &span.1 {
                if self.reaches(slot, start) {
                    out.push(slot);
                }
            }
        }
        for (_, span) in self.by_start.range(start..end) {
            for &slot in &span.1 {
                if self.reaches(slot, start) {
                    out.push(slot);
                }
            }
        }
    }

    /// Batch zero-intermediate-allocation version of [`Spans::slots_in`] across
    /// many `(start, end)` ranges (`VICTORY_INDIRECT_HEAP_FAST=1`): skips the
    /// temporary `Vec<u64>` from `overlapping`, eliminates the duplicate
    /// `by_start.get` lookup, and skips ranges strictly before the first span.
    fn slots_in_many(&self, ranges: &[(u64, u64)], out: &mut Vec<u32>) {
        let Some((&first_start, _)) = self.by_start.first_key_value() else {
            return;
        };
        let Some((&last_start, last_span)) = self.by_start.last_key_value() else {
            return;
        };
        for &(start, end) in ranges {
            if end <= start || end <= first_start {
                continue;
            }
            if start > last_start {
                if last_span.0 > start {
                    for &slot in &last_span.1 {
                        if self.reaches(slot, start) {
                            out.push(slot);
                        }
                    }
                }
                continue;
            }
            if start > first_start
                && let Some((_, span)) = self.by_start.range(..start).next_back()
                && span.0 > start
            {
                for &slot in &span.1 {
                    if self.reaches(slot, start) {
                        out.push(slot);
                    }
                }
            }
            for (_, span) in self.by_start.range(start..end) {
                for &slot in &span.1 {
                    if self.reaches(slot, start) {
                        out.push(slot);
                    }
                }
            }
        }
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        let mut out = Vec::new();
        self.slots_holding_into(start, end, &mut out);
        out
    }

    /// Zero-alloc variant of [`Spans::slots_holding`] appending directly into `out`.
    fn slots_holding_into(&self, start: u64, end: u64, out: &mut Vec<u32>) {
        if end <= start {
            return;
        }
        if !self.by_start.contains_key(&start)
            && let Some((_, span)) = self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start)
        {
            for &slot in &span.1 {
                if self.reaches(slot, start) {
                    out.push(slot);
                }
            }
        }
        for (_, span) in self.by_start.range(start..end) {
            for &slot in &span.1 {
                if self.reaches(slot, start) {
                    out.push(slot);
                }
            }
        }
    }

    /// Batch zero-intermediate-allocation version of [`Spans::slots_holding`]
    /// (`VICTORY_INDIRECT_HEAP_FAST=1`): eliminates per-range `Vec<u32>` and
    /// duplicate `contains_key(&start)` BTree searches.
    fn slots_holding_many(&self, ranges: &[(u64, u64)], out: &mut Vec<u32>) {
        let Some((&first_start, _)) = self.by_start.first_key_value() else {
            return;
        };
        let Some((&last_start, last_span)) = self.by_start.last_key_value() else {
            return;
        };
        for &(start, end) in ranges {
            if end <= start || end <= first_start {
                continue;
            }
            if start > last_start {
                if last_span.0 > start {
                    for &slot in &last_span.1 {
                        if self.reaches(slot, start) {
                            out.push(slot);
                        }
                    }
                }
                continue;
            }
            let mut iter = self.by_start.range(start..end).peekable();
            let exact_start = iter.peek().is_some_and(|&(&k, _)| k == start);
            if !exact_start
                && start > first_start
                && let Some((_, span)) = self.by_start.range(..start).next_back()
                && span.0 > start
            {
                for &slot in &span.1 {
                    if self.reaches(slot, start) {
                        out.push(slot);
                    }
                }
            }
            for (_, span) in iter {
                for &slot in &span.1 {
                    if self.reaches(slot, start) {
                        out.push(slot);
                    }
                }
            }
        }
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static PAGE_WRITTEN_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    PAGE_WRITTEN_PENDING.store(true, std::sync::atomic::Ordering::Release);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// `VICTORY_REMAP_EVERY_HEAP=1`: the ranges [`remapped`] notes go into one
/// bounded, sequence-numbered history ([`REMAP_HISTORY`]) instead of
/// [`REMAPPED`], and every view heap keeps its own cursor into it
/// (`HostHeap::remap_cursor`), so each heap's texture pass takes the
/// ranges noted since its own last pass; a heap whose cursor fell behind
/// what the history still holds looks at all its placed slots once. Off
/// (the default, and anything but `1`): one list, taken whole by the first
/// pass of any heap, as before. Upstream 6affb2ea ("keep the remap history
/// for every view heap, coalesced and bounded") with its fix 2fe2d4cc
/// (bursts compacted before history is evicted; the cursor moves on when
/// no slot matched); upstream measured nothing. Read once: the cursors are
/// only kept while it is on, so it cannot flip while the title runs.
fn remap_every_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_EVERY_HEAP").is_some_and(|v| v == "1"))
}

/// With [`remap_every_heap`]: the title memory the runtime mapped, unmapped
/// or wrote, shared by all view heaps ([`RemapQueue`]). Untouched when off.
static REMAP_HISTORY: Mutex<RemapQueue> = Mutex::new(RemapQueue::new());

/// Entries [`REMAP_HISTORY`] holds at most (as many as [`REMAPPED`] held
/// before it was dropped): 24 bytes each, under 1 MB.
const REMAP_LIMIT: usize = 1 << 15;

/// Ranges of memory numbered in the order they were noted: `latest` is the
/// number of the last noted, `evicted` that of the last one dropped to stay
/// within the limit (a cursor below it missed ranges), `published` that of
/// the last one when a heap last took a snapshot (ranges after it may still
/// be merged, those before not: some heap may have taken them).
struct RemapQueue {
    ranges: std::collections::VecDeque<(u64, (u64, u64))>,
    latest: u64,
    evicted: u64,
    published: u64,
}

impl RemapQueue {
    const fn new() -> Self {
        Self {
            ranges: std::collections::VecDeque::new(),
            latest: 0,
            evicted: 0,
            published: 0,
        }
    }

    /// Notes `[start, end)`. Merged into the last range when they touch or
    /// overlap and no heap took that one yet; when full, the ranges no heap
    /// took yet are joined first (bursts of several threads over the same
    /// textures), and only then are the oldest dropped. Whether any range
    /// was dropped.
    fn record(&mut self, start: u64, end: u64, limit: usize) -> bool {
        self.latest += 1;
        if limit == 0 {
            self.evicted = self.latest;
            return true;
        }
        if let Some((sequence, (last_start, last_end))) = self.ranges.back_mut()
            && *sequence > self.published
            && start <= *last_end
            && end >= *last_start
        {
            *sequence = self.latest;
            *last_start = (*last_start).min(start);
            *last_end = (*last_end).max(end);
            return false;
        }
        if self.ranges.len() < limit {
            self.ranges.push_back((self.latest, (start, end)));
            return false;
        }
        let published = self.published;
        let first_unpublished = self.ranges.partition_point(|&(sequence, _)| sequence <= published);
        if first_unpublished == self.ranges.len() {
            self.evicted = self.ranges.pop_front().unwrap().0;
            self.ranges.push_back((self.latest, (start, end)));
            return true;
        }
        let mut unpublished: Vec<(u64, u64)> = self.ranges.drain(first_unpublished..).map(|(_, range)| range).collect();
        unpublished.push((start, end));
        join(&mut unpublished);
        let mut dropped = false;
        let needed = first_unpublished + unpublished.len();
        if needed > limit {
            for _ in 0..(needed - limit).min(self.ranges.len()) {
                self.evicted = self.ranges.pop_front().unwrap().0;
                dropped = true;
            }
            let room = limit.saturating_sub(self.ranges.len());
            if unpublished.len() > room {
                self.evicted = self.latest;
                dropped = true;
                unpublished.drain(..unpublished.len() - room);
            }
        }
        for range in unpublished {
            self.ranges.push_back((self.latest, range));
        }
        dropped
    }

    /// The ranges noted after entry `cursor`, or `None` when some of them
    /// were dropped (the heap must look at all its slots).
    fn snapshot(&mut self, cursor: u64) -> Option<Vec<(u64, u64)>> {
        self.published = self.latest;
        if cursor < self.evicted {
            return None;
        }
        let first = self.ranges.partition_point(|&(sequence, _)| sequence <= cursor);
        Some(self.ranges.iter().skip(first).map(|&(_, range)| range).collect())
    }
}

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the start, with [`gone_neutral_on`]: slots given up as streamed out
/// and noted ([`HostHeap::texture_slot_gone`]), and of them those put first
/// in the queue when their memory was noted as mapped again
/// ([`HostHeap::texture_slots_remapped`]).
pub(crate) static GONE_NEUTRAL: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a slot given up as streamed out goes first in the queue when its
/// memory comes back (`VICTORY_GONE_NEUTRAL=1`; off by default: its place
/// among the others, as before). Port of upstream 5b6d24c7, where it is on
/// by default and also makes such a slot show the neutral texture instead
/// of a null view (black; upstream runs f-a3 and f-b1, 539 and 952 such
/// slots): here [`HostHeap::unmake`] shows the neutral texture already
/// (c9c53541), so only the queue part is new.
///
/// Read once (not `asked_for!`, so not for `VICTORY_AB`): the slots given up
/// are noted only while it is on; flipped on mid-run, the slots given up
/// before would keep their place, which is harmless but not what an A/B
/// would compare.
pub(crate) fn gone_neutral_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GONE_NEUTRAL").is_some_and(|v| v == "1"))
}

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    // While this thread changes many mappings at once ([`remapped_gathered`],
    // `VICTORY_MAP_ONCE=1`, ported from `59605c930`) the range waits for the
    // queue until the end of them.
    let kept = GATHERED.with_borrow_mut(|kept| match kept {
        Some(kept) => {
            kept.push((at, len));
            true
        }
        None => false,
    });
    if kept {
        return;
    }
    record_ranges([(at, len)]);
}

thread_local! {
    /// The ranges [`remapped`] keeps for the queue while this thread is in
    /// [`remapped_gathered`]; `None` outside it.
    static GATHERED: std::cell::RefCell<Option<Vec<(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, which changes many mappings of title memory on this thread
/// (`VICTORY_MAP_ONCE=1`, the GPU's page-mapping copies): the ranges it tells
/// [`remapped`] of go into the queue at its end, in order, under one taking of
/// the queue's lock rather than one per range. Inside another such call:
/// deferred to the outer one.
pub(crate) fn remapped_gathered<R>(f: impl FnOnce() -> R) -> R {
    /// At the end (or a panic): flush what was kept into the queue.
    struct Flush;
    impl Drop for Flush {
        fn drop(&mut self) {
            if let Some(kept) = GATHERED.with_borrow_mut(Option::take) {
                record_ranges(kept);
            }
        }
    }
    if GATHERED.with_borrow(Option::is_some) {
        return f();
    }
    GATHERED.with_borrow_mut(|kept| *kept = Some(Vec::new()));
    let _flush = Flush;
    f()
}

/// Notes ranges in order while holding the texture invalidation queue lock
/// once (for whichever of [`REMAP_HISTORY`] or [`REMAPPED`] is active).
fn record_ranges(spans: impl IntoIterator<Item = (usize, usize)>) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    if remap_every_heap() {
        let mut history = None;
        for (at, len) in spans {
            let (start, end) = (at as u64, at.saturating_add(len) as u64);
            if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
                continue;
            }
            let history = history.get_or_insert_with(|| REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner()));
            // Counted as below; [2] counts notes that dropped history.
            STALE[1].fetch_add(1, Relaxed);
            if history.record(start, end, REMAP_LIMIT) {
                STALE[2].fetch_add(1, Relaxed);
            }
        }
        return;
    }
    let fast = crate::heap_marks::indirect_heap_fast();
    let mut ranges = None;
    for (at, len) in spans {
        let (start, end) = (at as u64, at.saturating_add(len) as u64);
        if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
            continue;
        }
        let ranges = ranges.get_or_insert_with(|| REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        STALE[1].fetch_add(1, Relaxed);
        // Pages are mapped one after the other (and under VICTORY_INDIRECT_HEAP_FAST=1,
        // overlapping/repeated consecutive ranges are coalesced immediately).
        if let Some(last) = ranges.last_mut() {
            if last.1 == start {
                last.1 = end;
                continue;
            }
            if fast && start <= last.1 && end >= last.0 {
                last.0 = last.0.min(start);
                last.1 = last.1.max(end);
                continue;
            }
        }
        if ranges.len() >= MOST {
            // No pass runs (no shader that picks textures by index is bound):
            // the slots there are looked at when they are due, as before.
            STALE[2].fetch_add(ranges.len() as u64, Relaxed);
            ranges.clear();
        }
        ranges.push((start, end));
    }
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Whether a slot's table stamp ([`HostHeap::tabled`]: the frame a draw's
/// table last showed it, plus one, in 31 bits; 0 never) is later than frame
/// `cutoff`, seen from frame `frame`. A stamp without [`TABLED_READ`] counts
/// too (a table showed the slot; whether the shader read it then is not
/// known): the answer errs toward "used". For slot eviction
/// (`crate::resource::slot_evict`; memory stack by skornuta,
/// skornuta/victory-memory-stack 57fb136, GPL-3.0).
pub(crate) fn seen_since(stamp: u32, cutoff: u64, frame: u64) -> bool {
    let stamp = stamp & !TABLED_READ;
    if stamp == 0 {
        return false;
    }
    let mask = !TABLED_READ;
    let now = (frame as u32).wrapping_add(1) & mask;
    let cut = (cutoff as u32).wrapping_add(1) & mask;
    // Ages back from now, in the stamps' 31 bits.
    let age = now.wrapping_sub(stamp) & mask;
    let limit = now.wrapping_sub(cut) & mask;
    age < limit
}

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table; of the latter, those a draw read again in the
/// frame of their first read ([`tabled_reread`]).
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// Whether a table read of a slot the queue holds leaves it out also when
/// the slot was read through a table before in the same frame
/// (`VICTORY_TABLED_REREAD=1`; off: once a frame, as before).
///
/// A slot leaves the queue at its first table read of a frame only. The
/// title rewrites tables' slots while it records (a table per draw), so a
/// slot written after that read waits in the queue `TABLED_GRACE` frames
/// for a draw, and the draws that read it in the same frame do not take it
/// out: the pass takes it 8 frames later and finds it uploaded by those
/// draws, or nothing to do (17,000-58,000 slots in 5 s of a cutscene,
/// coolfox-20261126-223059; analysis 6.6). On, such a read takes it out
/// (asked by the queue's marks: needs `VICTORY_QUEUE_MARKS` on), and the
/// draw's gate for records it told of already (`Listed::tabled`) lets a
/// slot the queue holds through. Off by default: what a shader that picks
/// such a slot by index sees then comes from the draw's making of it, not
/// the pass's 8 frames later (a candidate of the flicker at scene loads,
/// analysis 6.12).
pub(crate) fn tabled_reread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_REREAD").is_some_and(|v| v == "1"))
        || (crate::descriptor::desc_slot_fast() && !crate::residency::critical_commit())
}

/// Whether the pass over textures picked by index maintains an active/dormant
/// slot set and skips known no-op slot visits (`VICTORY_TEX_SKIP=1`; off when
/// unset: exact `rel/v2.1-rc2` path).
pub(crate) fn tex_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_TEX_SKIP");
        if on {
            tracing::info!("VICTORY_TEX_SKIP=1: active/dormant texture queue and no-op slot skip enabled");
        }
        on
    })
}

/// Result of [`HostHeap::texture_slot_gone_state`] for an unmapped slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AwayState {
    /// Slot was not made (nothing to unmake); safe to park.
    Idle,
    /// Slot is still made and waiting on the `AWAY_MS` unmake timer; keep active.
    Counting,
    /// Slot was just unmade (now null); safe to park.
    Unmade,
}

type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

pub(crate) static PARTIAL_FORGOTTEN: AtomicU64 = AtomicU64::new(0);

fn partial_forget() -> bool {
    crate::asked_for!("VICTORY_TEX_PARTIAL_FORGET")
}

/// Whether `TextureQueue` serves unuploaded bindless textures (streamed-in,
/// partial-mapped, and newly written/remapped slots) ahead of expired
/// draw-table slots, already-uploaded whole rechecks (`FLAG_CHECKED`), and
/// previously unmapped polls (`looks > 0`), with bounded interleaving so
/// expired table slots and whole rechecks never starve (`VICTORY_TEX_ORDER=1`;
/// off when unset = exact legacy order).
fn tex_order_on() -> bool {
    let on = crate::asked_for!("VICTORY_TEX_ORDER");
    if on {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                "texture queue serves urgent and fresh bindless slots ahead of expired table slots, whole rechecks and unmapped polls with anti-starvation interleaving (VICTORY_TEX_ORDER=1)"
            );
        });
    }
    on
}

/// Entry flag: the slot was uploaded whole and has a fingerprint in
/// [`TextureQueue::checked`] (`checked.2 != 0`).
const FLAG_CHECKED: u8 = 1 << 0;
/// Entry flag: the slot was uploaded in part and has a mapped-bytes count
/// (`>= 1`) in [`TextureQueue::mapped`].
const FLAG_MAPPED: u8 = 1 << 1;
/// Entry flag: a slot given up as streamed out whose memory came back
/// ([`TextureQueue::changed_soon`], with [`gone_neutral_on`]): taken with the
/// slots looked at before, the first of a pass.
const FLAG_SOON: u8 = 1 << 2;
/// Entry flag: a write into a recently draw-tabled slot delayed by
/// `TABLED_GRACE` (`due > frame`): with [`tex_order_on`], served after
/// genuine fresh bindless slots so expired table writes do not starve them.
const FLAG_TABLED: u8 = 1 << 3;
/// Entry flag: an unmapped (`away`) slot parked in the dormant suffix of
/// [`TextureQueue::entries`] (`VICTORY_TEX_SKIP=1`), skipped by queue scans
/// until woken by a descriptor write, memory remap/alloc, or drop safety net.
const FLAG_DORMANT: u8 = 1 << 4;
/// Sentinel index in [`Due::again`] meaning the slot has no [`Checked`] entry.
const NO_CHECKED: u32 = u32::MAX;

/// Hot per-slot record in [`TextureQueue::entries`]: packed to 32 bytes so
/// scanning the queue for due slots touches half as many cache lines, with
/// cold recheck/partial-mapped fields split into side maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// The title descriptor slot index.
    index: u32,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bitmask of [`FLAG_CHECKED`], [`FLAG_MAPPED`], [`FLAG_SOON`] and [`FLAG_TABLED`].
    flags: u8,
}

const _: () = assert!(std::mem::size_of::<Entry>() == 32);

/// Which title slots the queue of textures picked by index holds, readable
/// without its lock: for each slot the write number of its entry (0: none),
/// plus the queue's monotonic write counter and whether any slots are held
/// back for lack of card room. Changed only by the queue itself, under its
/// lock; read without it by the places that would change nothing if they took
/// it: a slot's record noted that takes out a slot the queue does not hold,
/// or keeps one it holds (`seen`); a table read or a stale view that takes
/// out a slot it does not hold. Whoever reads a mark while the queue changes
/// it sees the slot as it was just before or just after: as if it had taken
/// the lock a moment earlier or later, which it may always have done.
///
/// The recording threads, the heaps' records thread and the draws note
/// every slot record they make here: the line split by place (18ff932) says
/// how many of the lock's takings changed nothing, and how long everyone
/// waited for it (33-44 s of other threads in a run of 150 s before, against
/// 3.8-5.2 s of the pass: coolfox-20261126-232343, -233017).
/// `VICTORY_QUEUE_MARKS=0`: the lock is taken every time, as before.
#[derive(Default)]
pub(crate) struct QueueMarks {
    slots: Box<[std::sync::atomic::AtomicU64]>,
    writes: std::sync::atomic::AtomicU64,
    has_held: std::sync::atomic::AtomicBool,
    len: std::sync::atomic::AtomicUsize,
    mapped_count: std::sync::atomic::AtomicUsize,
    checked_count: std::sync::atomic::AtomicUsize,
}

impl QueueMarks {
    fn new(count: usize) -> Self {
        QueueMarks {
            slots: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            writes: std::sync::atomic::AtomicU64::new(0),
            has_held: std::sync::atomic::AtomicBool::new(false),
            len: std::sync::atomic::AtomicUsize::new(0),
            mapped_count: std::sync::atomic::AtomicUsize::new(0),
            checked_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Under the queue's lock: slot `index` holds the entry of write
    /// `write` (0: none).
    fn set(&self, index: u32, write: u64) {
        if let Some(mark) = self.slots.get(index as usize) {
            mark.store(write, std::sync::atomic::Ordering::Release);
        }
    }

    /// The write of slot `index`'s entry (0: none); `None`: not known here
    /// (past the marks), the queue knows.
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.slots.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the queue's lock: records the latest write counter.
    fn note_write(&self, write: u64) {
        self.writes.store(write, std::sync::atomic::Ordering::Release);
    }

    /// The queue's write counter, read without its lock.
    fn writes(&self) -> u64 {
        self.writes.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Under the queue's lock: records whether any slots are held back.
    fn set_held(&self, held: bool) {
        self.has_held.store(held, std::sync::atomic::Ordering::Release);
    }

    /// Whether any slots are currently held back for lack of card room.
    fn has_held(&self) -> bool {
        self.has_held.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Under the queue's lock: records the number of queued entries.
    fn set_len(&self, len: usize) {
        self.len.store(len, std::sync::atomic::Ordering::Release);
    }

    /// Current entry count, read without the lock.
    fn len(&self) -> usize {
        self.len.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Under the queue's lock: records the number of partially-mapped entries.
    fn set_mapped_count(&self, count: usize) {
        self.mapped_count.store(count, std::sync::atomic::Ordering::Release);
    }

    /// Current partially-mapped entry count, read without the lock.
    fn mapped_count(&self) -> usize {
        self.mapped_count.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Under the queue's lock: records the number of whole-recheck entries.
    fn set_checked_count(&self, count: usize) {
        self.checked_count.store(count, std::sync::atomic::Ordering::Release);
    }

    /// Current whole-recheck entry count, read without the lock.
    fn checked_count(&self) -> usize {
        self.checked_count.load(std::sync::atomic::Ordering::Acquire)
    }

    /// With `VICTORY_DESC_SLOT_FAST=1` (`QueueIngress`): `slots[index]` stores
    /// `(seq << 1) | present_bit` where `seq` is monotonically increasing across
    /// all shards and `MADE_DUE` so lock-free reads and concurrent `TELL::Done`
    /// removals can never clobber a newer write.
    #[inline]
    fn fast_queued(&self, index: u32) -> Option<bool> {
        Some(self.slots.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire) & 1 != 0)
    }

    #[inline]
    fn fast_write(&self, index: u32) -> Option<u64> {
        let raw = self.slots.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        Some(if raw & 1 != 0 { raw >> 1 } else { 0 })
    }

    #[inline]
    fn cas_max_state(&self, index: u32, seq: u64, present: bool) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let Some(atom) = self.slots.get(index as usize) else {
            return true;
        };
        let target = (seq << 1) | u64::from(present);
        let mut cur = atom.load(Acquire);
        loop {
            if (cur >> 1) >= seq {
                return false;
            }
            match atom.compare_exchange_weak(cur, target, AcqRel, Acquire) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn clear_if_write(&self, index: u32, expected_write: u64) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let Some(atom) = self.slots.get(index as usize) else {
            return false;
        };
        let expected = (expected_write << 1) | 1;
        let cleared = expected_write << 1;
        atom.compare_exchange(expected, cleared, AcqRel, Acquire).is_ok()
    }
}

/// Cache-line-aligned wrapper preventing false sharing between ingress shards.
#[repr(align(64))]
struct CachePadded<T>(T);

const INGRESS_SHARDS: usize = 64;

#[inline]
fn ingress_shard(index: u32) -> usize {
    ((index as usize) ^ ((index as usize) >> 6)) & (INGRESS_SHARDS - 1)
}

#[derive(Clone, Copy, Debug)]
enum IngressOp {
    Write { index: u32, seq: u64, frame: u64, due: u64, seen: bool },
    Remove { index: u32, seq: u64, is_table: bool, is_reread: bool },
}

impl IngressOp {
    #[inline]
    fn seq(&self) -> u64 {
        match *self {
            IngressOp::Write { seq, .. } | IngressOp::Remove { seq, .. } => seq,
        }
    }
}

/// 64-shard slot-partitioned ingress buffer for [`TextureQueue`]
/// (`VICTORY_DESC_SLOT_FAST=1`): absorbs `WRITE`, `TABLE`, and `STALE` updates
/// without ever acquiring the global `HostHeap::textures` lock, linearized via
/// monotonic `next_seq` and `(seq << 1) | present` `QueueMarks`.
struct QueueIngress {
    next_seq: CachePadded<AtomicU64>,
    dirty_mask: CachePadded<AtomicU64>,
    shards: [CachePadded<Mutex<Vec<IngressOp>>>; INGRESS_SHARDS],
}

impl QueueIngress {
    fn new() -> Self {
        Self {
            next_seq: CachePadded(AtomicU64::new(1)),
            dirty_mask: CachePadded(AtomicU64::new(0)),
            shards: std::array::from_fn(|_| CachePadded(Mutex::new(Vec::new()))),
        }
    }

    #[inline]
    fn alloc_seq(&self) -> u64 {
        self.next_seq.0.fetch_add(1, Ordering::AcqRel)
    }

    #[inline]
    fn latest_seq(&self) -> u64 {
        self.next_seq.0.load(Ordering::Acquire).saturating_sub(1)
    }

    fn push_write(&self, marks: &QueueMarks, index: u32, frame: u64, due: u64, seen: bool) -> bool {
        let s = ingress_shard(index);
        let mut shard = self.shards[s].0.lock().unwrap_or_else(|e| e.into_inner());
        if seen && marks.fast_queued(index) == Some(true) {
            return false;
        }
        let seq = self.alloc_seq();
        marks.cas_max_state(index, seq, true);
        shard.push(IngressOp::Write { index, seq, frame, due, seen });
        self.dirty_mask.0.fetch_or(1u64 << s, Ordering::Release);
        true
    }

    fn push_remove(&self, marks: &QueueMarks, index: u32, is_table: bool, is_reread: bool) -> bool {
        let s = ingress_shard(index);
        let mut shard = self.shards[s].0.lock().unwrap_or_else(|e| e.into_inner());
        if marks.fast_queued(index) == Some(false) {
            return false;
        }
        let seq = self.alloc_seq();
        marks.cas_max_state(index, seq, false);
        shard.push(IngressOp::Remove { index, seq, is_table, is_reread });
        self.dirty_mask.0.fetch_or(1u64 << s, Ordering::Release);
        true
    }

    fn drain_into(&self, out: &mut Vec<IngressOp>) {
        out.clear();
        let mut mask = self.dirty_mask.0.swap(0, Ordering::AcqRel);
        if mask == 0 {
            return;
        }
        let mut dirty_shards = 0u32;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut shard = self.shards[s].0.lock().unwrap_or_else(|e| e.into_inner());
            if !shard.is_empty() {
                dirty_shards += 1;
                out.extend(shard.drain(..));
                if shard.capacity() > 256 {
                    shard.shrink_to(256);
                }
            }
        }
        if dirty_shards > 1 && out.len() > 1 {
            out.sort_unstable_by_key(IngressOp::seq);
        }
    }
}

/// Whether the texture queue's lock optimizations are enabled
/// (`VICTORY_QUEUE_SNAPSHOT=1`; off by default, unset = today's exact path).
///
/// When enabled:
/// 1. Read-only queue queries (`DUE`, `checked`, `mapped`, `all_due`, `texture_news`)
///    take a shared read lock (or skip the lock via atomic empty-set counters).
/// 2. `texture_slots_due_known` copies the dense 32-byte entries into a thread-local
///    buffer under the shared read lock, scans outside any lock, and fills deferred
///    `Checked` records with write-generation verification (hand-ported from
///    FoxHound `e10d6b4`, `readmet3xt-lab`, GPL-3.0-or-later).
/// 3. Bulk descriptor mirroring loops (`sync_heaps`, `CopyDescriptors`,
///    `mirror_range`, `heap_buffer_pass`, `table_entry`) batch `WRITE` updates via
///    linearizable `QueueFlusher` with `slot_state` Dekker verification and
///    stamp draw-tabled slots before queueing (hand-ported from upstream
///    `029e24a8b` + `5b485d0b4` `qlfu` and `9fdfa31ca` `danielibabet`, GPL-3.0-or-later).
pub(crate) fn queue_snapshot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_SNAPSHOT").is_some_and(|v| v == "1"))
}

/// Whether the lock-free read-snapshot / batched queue flush path is active
/// (`VICTORY_QUEUE_SNAPSHOT=1` or `VICTORY_INDIRECT_HEAP_FAST=1`).
#[inline]
pub(crate) fn queue_snapshot_active() -> bool {
    queue_snapshot() || crate::heap_marks::indirect_heap_fast()
}

/// Whether the queue's marks ([`QueueMarks`]) spare its lock
/// (`VICTORY_QUEUE_MARKS=0`: not).
fn queue_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_MARKS").is_none_or(|v| v != "0"))
}

/// The queue's lock was not taken at place `site` (`super::queue_site`), as
/// nothing would have changed: counted in `super::QUEUE_LOCK`, by the
/// thread in batches (these happen hundreds of thousands of times in five
/// seconds, on many threads at once).
fn not_taken(site: usize) {
    use super::queue_site::COUNT;
    const BATCH: u32 = 64;
    thread_local! {
        static NOT_TAKEN: std::cell::Cell<[u32; COUNT]> = const { std::cell::Cell::new([0; COUNT]) };
    }
    NOT_TAKEN.with(|n| {
        let mut counts = n.get();
        counts[site] += 1;
        if counts[site] >= BATCH {
            super::QUEUE_LOCK[3][site].fetch_add(u64::from(counts[site]), std::sync::atomic::Ordering::Relaxed);
            counts[site] = 0;
        }
        n.set(counts);
    });
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not; the slot leaves the queue as
/// a buffer view's would).
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out
/// (`draw.rs` `heap_textures`, the first of its "nothing to bring up to
/// date"). The title writes such views into its tables' slots every frame,
/// so they are queued again and again, take the queue's lock, and stand
/// among the slots due (58,978 of 90,699 slots the pass took in 5 s of a
/// cutscene found nothing to do, coolfox-20261126-233017 18:02:23; the line
/// of 18ff932 says how many of those were such views). Off by default: the
/// slots due are fewer, so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
///
/// Dense `entries` + `by_slot` index keeps full-queue scans contiguous in
/// cache and slot updates O(1); cold recheck and partial-mapped metadata live
/// in side maps keyed by slot and guarded by entry flags.
pub(crate) struct TextureQueue {
    /// Dense 32-byte hot entries; `by_slot[index] == pos` iff
    /// `entries[pos].index == index`. Entries in `0..active_len` are active;
    /// entries in `active_len..` are dormant (`FLAG_DORMANT`, `due == u64::MAX`)
    /// and skipped by scans when `VICTORY_TEX_SKIP=1`.
    entries: Vec<Entry>,
    /// Number of active entries at the front of `entries` (`<= entries.len()`).
    active_len: usize,
    /// O(1)-maintained global census counters across all entries:
    /// `[0]` waiting for memory (`!mapped && !checked && looks > 0`),
    /// `[1]` uploaded in part (`mapped`),
    /// `[2]` uploaded whole waiting for recheck (`!mapped && checked`).
    counts: [u64; 3],
    /// Conservative lower bound on `e.due` across `entries[..active_len]`
    /// (`u64::MAX` when no active entries exist), refreshed on active scans.
    min_active_due: std::sync::atomic::AtomicU64,
    by_slot: FastMap<u32, u32>,
    /// Cold metadata for slots uploaded whole and waiting for a look again;
    /// contains `index` iff the entry's [`FLAG_CHECKED`] bit is set (`c.2 != 0`).
    checked: FastMap<u32, Checked>,
    /// Cold metadata for slots uploaded in part (`>= 1` mapped bytes);
    /// contains `index` iff the entry's [`FLAG_MAPPED`] bit is set.
    mapped: FastMap<u32, u64>,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: FastMap<u32, u64>,
    writes: u64,
    /// What the queue holds, for reading without the lock (the host heap
    /// keeps the same; none in tests made without a heap).
    marks: std::sync::Arc<QueueMarks>,
    /// Reusable scratch buffer for draining [`QueueIngress`] shards under lock.
    drain_scratch: Vec<IngressOp>,
}

impl Default for TextureQueue {
    fn default() -> Self {
        TextureQueue {
            entries: Vec::new(),
            active_len: 0,
            counts: [0; 3],
            min_active_due: std::sync::atomic::AtomicU64::new(u64::MAX),
            by_slot: FastMap::default(),
            checked: FastMap::default(),
            mapped: FastMap::default(),
            held: FastMap::default(),
            writes: 0,
            marks: std::sync::Arc::default(),
            drain_scratch: Vec::new(),
        }
    }
}

impl TextureQueue {
    /// An empty queue whose marks are `marks`.
    fn with_marks(marks: std::sync::Arc<QueueMarks>) -> Self {
        TextureQueue { marks, ..Default::default() }
    }

    #[inline]
    fn entry_census_kind(e: &Entry) -> Option<usize> {
        if e.flags & FLAG_MAPPED != 0 {
            Some(1)
        } else if e.flags & FLAG_CHECKED != 0 {
            Some(2)
        } else if e.looks > 0 {
            Some(0)
        } else {
            None
        }
    }

    #[inline]
    fn add_count(&mut self, e: &Entry) {
        if let Some(k) = Self::entry_census_kind(e) {
            self.counts[k] += 1;
        }
    }

    #[inline]
    fn sub_count(&mut self, e: &Entry) {
        if let Some(k) = Self::entry_census_kind(e) {
            self.counts[k] -= 1;
        }
    }

    #[inline]
    fn note_active_due(&self, due: u64) {
        self.min_active_due.fetch_min(due, std::sync::atomic::Ordering::Relaxed);
    }

    /// Moves `entries[pos]` from the dormant suffix (`pos >= active_len`) into
    /// the active prefix, returning its new position (`< active_len`).
    #[inline]
    fn activate_pos(&mut self, pos: usize) -> usize {
        debug_assert!(pos >= self.active_len);
        let dst = self.active_len;
        if pos != dst {
            self.entries.swap(pos, dst);
            let a_idx = self.entries[dst].index;
            let b_idx = self.entries[pos].index;
            self.by_slot.insert(a_idx, dst as u32);
            self.by_slot.insert(b_idx, pos as u32);
        }
        self.active_len += 1;
        dst
    }

    /// Moves `entries[pos]` from the active prefix (`pos < active_len`) into
    /// the dormant suffix, returning its new position (`>= active_len`).
    #[inline]
    fn park_pos(&mut self, pos: usize) -> usize {
        debug_assert!(pos < self.active_len);
        let dst = self.active_len - 1;
        if pos != dst {
            self.entries.swap(pos, dst);
            let a_idx = self.entries[dst].index;
            let b_idx = self.entries[pos].index;
            self.by_slot.insert(a_idx, dst as u32);
            self.by_slot.insert(b_idx, pos as u32);
        }
        self.active_len = dst;
        dst
    }

    /// Whether slot `index` is currently parked in the dormant suffix.
    fn is_dormant(&self, index: u32) -> bool {
        self.by_slot.get(&index).is_some_and(|&pos| (pos as usize) >= self.active_len)
    }

    fn entry(&self, index: u32) -> Option<&Entry> {
        let &pos = self.by_slot.get(&index)?;
        Some(&self.entries[pos as usize])
    }

    /// Slot `index` holds fresh `entry` (no `FLAG_CHECKED` or `FLAG_MAPPED`) now.
    fn put(&mut self, index: u32, entry: Entry) {
        self.marks.set(index, entry.write);
        self.put_body(index, entry);
    }

    /// As [`TextureQueue::put`] for `VICTORY_DESC_SLOT_FAST=1`, updating `marks`
    /// with monotonic `(seq << 1) | 1` CAS-max so concurrent shard writes are
    /// never clobbered backwards.
    fn put_with_seq(&mut self, index: u32, entry: Entry) {
        self.marks.cas_max_state(index, entry.write, true);
        self.put_body(index, entry);
    }

    fn put_body(&mut self, index: u32, entry: Entry) {
        debug_assert_eq!(entry.index, index);
        debug_assert_eq!(entry.flags & (FLAG_CHECKED | FLAG_MAPPED), 0);
        if let Some(&pos) = self.by_slot.get(&index) {
            let mut pos = pos as usize;
            let old = self.entries[pos];
            self.sub_count(&old);
            if pos >= self.active_len {
                pos = self.activate_pos(pos);
            }
            self.entries[pos] = entry;
            self.add_count(&entry);
            self.note_active_due(entry.due);
            if old.flags & FLAG_CHECKED != 0 {
                self.checked.remove(&index);
                self.marks.set_checked_count(self.checked.len());
            }
            if old.flags & FLAG_MAPPED != 0 {
                self.mapped.remove(&index);
                self.marks.set_mapped_count(self.mapped.len());
            }
        } else {
            let pos = self.entries.len();
            self.entries.push(entry);
            self.by_slot.insert(index, pos as u32);
            self.activate_pos(pos);
            self.add_count(&entry);
            self.note_active_due(entry.due);
            self.marks.set_len(self.entries.len());
        }
    }

    /// Slot `index` leaves the queue; whether it was there.
    fn take_out(&mut self, index: u32) -> bool {
        if self.take_out_body(index).is_some() {
            self.marks.set(index, 0);
            true
        } else {
            false
        }
    }

    /// As [`TextureQueue::take_out`] for `VICTORY_DESC_SLOT_FAST=1` ingress
    /// removals, updating `marks` via `cas_max_state(index, seq, false)`.
    fn take_out_with_seq(&mut self, index: u32, seq: u64) -> bool {
        let removed = self.take_out_body(index).is_some();
        self.marks.cas_max_state(index, seq, false);
        removed
    }

    /// As [`TextureQueue::take_out`] for `Told::Done` under `VICTORY_DESC_SLOT_FAST=1`,
    /// clearing `marks[index]` only if it still equals `expected_write`.
    fn take_out_keep_newer(&mut self, index: u32, expected_write: u64) -> bool {
        if self.same_pos(index, expected_write).is_some() {
            let _ = self.take_out_body(index);
            self.marks.clear_if_write(index, expected_write);
            true
        } else {
            false
        }
    }

    fn take_out_body(&mut self, index: u32) -> Option<Entry> {
        let pos = self.by_slot.remove(&index)?;
        let pos = pos as usize;
        let removed = self.entries[pos];
        debug_assert_eq!(removed.index, index);
        self.sub_count(&removed);
        if pos < self.active_len {
            let last_active = self.active_len - 1;
            if pos != last_active {
                self.entries[pos] = self.entries[last_active];
                self.by_slot.insert(self.entries[pos].index, pos as u32);
            }
            self.active_len = last_active;
            let _ = self.entries.swap_remove(last_active);
            if let Some(moved) = self.entries.get(last_active) {
                self.by_slot.insert(moved.index, last_active as u32);
            }
        } else {
            let _ = self.entries.swap_remove(pos);
            if let Some(moved) = self.entries.get(pos) {
                self.by_slot.insert(moved.index, pos as u32);
            }
        }
        if removed.flags & FLAG_CHECKED != 0 {
            self.checked.remove(&index);
            self.marks.set_checked_count(self.checked.len());
        }
        if removed.flags & FLAG_MAPPED != 0 {
            self.mapped.remove(&index);
            self.marks.set_mapped_count(self.mapped.len());
        }
        self.marks.set_len(self.entries.len());
        Some(removed)
    }

    /// Applies drained [`QueueIngress`] ops in ascending `seq` order under the
    /// `TextureQueue` write lock.
    fn apply_ingress(&mut self, ingress: &QueueIngress) {
        let mut ops = std::mem::take(&mut self.drain_scratch);
        ingress.drain_into(&mut ops);
        for op in ops.drain(..) {
            match op {
                IngressOp::Write { index, seq, frame, due, seen } => {
                    if let Some(existing) = self.entry(index)
                        && (existing.write >= seq || seen)
                    {
                        continue;
                    }
                    self.writes = self.writes.max(seq);
                    self.marks.note_write(self.writes);
                    let flags = if due > frame { FLAG_TABLED } else { 0 };
                    self.put_with_seq(index, Entry { due, written: frame, write: seq, index, looks: 0, flags });
                }
                IngressOp::Remove { index, seq, is_table, is_reread } => {
                    let should_remove = self.entry(index).is_some_and(|e| e.write < seq);
                    if should_remove && self.take_out_with_seq(index, seq) && is_table {
                        TABLED_WRITES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if is_reread {
                            TABLED_WRITES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        if ops.capacity() > 4096 {
            ops.shrink_to(4096);
        }
        self.drain_scratch = ops;
    }

    /// As [`TextureQueue::changed`] using an externally allocated monotonic `seq`
    /// from [`QueueIngress`].
    fn changed_with_seq(&mut self, index: u32, frame: u64, due: u64, seq: u64) {
        self.writes = self.writes.max(seq);
        self.marks.note_write(self.writes);
        let due = self.entry(index).map_or(due, |e| e.due.min(due));
        self.put_with_seq(index, Entry { due, written: frame, write: seq, index, looks: 0, flags: 0 });
    }

    fn changed_soon_with_seq(&mut self, index: u32, frame: u64, due: u64, seq: u64) {
        self.changed_with_seq(index, frame, due, seq);
        if let Some(&pos) = self.by_slot.get(&index) {
            self.entries[pos as usize].flags |= FLAG_SOON;
        }
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        let _ = self.written_returning(index, frame, due, seen);
    }

    fn written_returning(&mut self, index: u32, frame: u64, due: u64, seen: bool) -> Option<u64> {
        if seen && self.by_slot.contains_key(&index) {
            return None;
        }
        self.writes += 1;
        let write = self.writes;
        self.marks.note_write(write);
        let flags = if due > frame { FLAG_TABLED } else { 0 };
        self.put(index, Entry { due, written: frame, write, index, looks: 0, flags });
        Some(write)
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _) = self.due_and_census(frame);
        due.order(max)
    }

    /// [`TextureQueue::due`]'s slots, not in order yet, and
    /// [`TextureQueue::census`], in one look at every slot: what the queue's
    /// lock is held for. The order is made after it is let go
    /// ([`Due::ordered`]). Ordered under the lock, the queue of some 40,000
    /// slots in the first gameplay area kept it 1-5 ms a pass, and the
    /// title's recording threads, whose every descriptor copy notes its slot
    /// here, waited that long behind it (run timeline, 2026-11-26).
    fn collect_due_and_census(&self, frame: u64, due: &mut Due) -> [u64; 6] {
        self.collect_due_and_census_mode(frame, due, tex_skip(), tex_order_on())
    }

    #[cfg(test)]
    fn collect_due_and_census_with(&self, frame: u64, due: &mut Due, skip: bool) -> [u64; 6] {
        self.collect_due_and_census_mode(frame, due, skip, false)
    }

    fn collect_due_and_census_mode(&self, frame: u64, due: &mut Due, skip: bool, prioritized: bool) -> [u64; 6] {
        if skip {
            let base = [self.entries.len() as u64, 0, self.counts[0], self.counts[1], 0, self.counts[2]];
            if self.active_len == 0 || frame < self.min_active_due.load(std::sync::atomic::Ordering::Relaxed) {
                return base;
            }
            let (c, next_min) = scan_due_with(
                &self.entries[..self.active_len],
                frame,
                due,
                prioritized,
                Some(base),
                |index| self.checked.get(&index).copied(),
                None,
            );
            self.min_active_due.store(next_min, std::sync::atomic::Ordering::Relaxed);
            return c;
        }
        scan_due_with(
            &self.entries,
            frame,
            due,
            prioritized,
            None,
            |index| self.checked.get(&index).copied(),
            None,
        )
        .0
    }

    /// Copies the dense 32-byte entries into `into` for scanning outside the
    /// lock ([`queue_snapshot`]; hand-ported from FoxHound `e10d6b4`).
    fn copy_entries(&self, into: &mut Vec<Entry>) {
        into.clear();
        into.extend_from_slice(&self.entries);
    }

    /// Copies only the active prefix when `VICTORY_TEX_SKIP=1` is enabled,
    /// returning `Err(census)` immediately when nothing active can be due at
    /// `frame`, or `Ok(base_counts)` after copying `entries[..active_len]`.
    fn copy_active_entries(&self, frame: u64, into: &mut Vec<Entry>) -> Result<[u64; 6], [u64; 6]> {
        let base = [self.entries.len() as u64, 0, self.counts[0], self.counts[1], 0, self.counts[2]];
        if self.active_len == 0 || frame < self.min_active_due.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(base);
        }
        into.clear();
        into.extend_from_slice(&self.entries[..self.active_len]);
        Ok(base)
    }

    /// Returns the [`Checked`] record of `index` only if its entry still holds
    /// write generation `write`, preventing a torn read between snapshot copy
    /// and record lookup.
    fn checked_if_same(&self, index: u32, write: u64) -> Option<Checked> {
        self.same_pos(index, write)?;
        self.checked.get(&index).copied()
    }

    #[cfg(test)]
    fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        self.due_and_census_with(frame, tex_order_on())
    }

    #[cfg(test)]
    fn due_and_census_with(&self, frame: u64, prioritized: bool) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let c = self.collect_due_and_census_mode(frame, &mut due, tex_skip(), prioritized);
        (due, c)
    }

    /// Every queued slot due at `frame`, and whether it was already uploaded
    /// (in part, or whole and waiting for another look).
    fn all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        self.entries[..self.active_len]
            .iter()
            .filter(|e| e.due <= frame)
            .map(|e| (e.index, e.flags & (FLAG_MAPPED | FLAG_CHECKED) != 0))
            .collect()
    }

    /// Whether slot `index` was already uploaded before (out of the queue, or
    /// queued after an upload in part or whole).
    fn was_uploaded(&self, index: u32) -> bool {
        self.entry(index).is_none_or(|e| e.flags & (FLAG_MAPPED | FLAG_CHECKED) != 0)
    }

    /// Diagnostic description of slot `index` at `frame`.
    #[cfg(feature = "diagnostics")]
    fn slot_state(&self, index: u32, frame: u64) -> String {
        match self.entry(index) {
            None => "not queued".into(),
            Some(e) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if e.due <= frame { "now".to_string() } else { format!("@{}", e.due) },
                e.written,
                e.looks,
                self.mapped(index),
                e.flags & FLAG_CHECKED != 0
            ),
        }
    }
}

/// What [`TextureQueue::recheck`] noted of a slot uploaded whole: where its
/// memory is (address, bytes), its fingerprint, the looks that found it
/// unchanged, the frame of the upload.
pub(crate) type Checked = (u64, u64, u64, u8, u64);

/// What the pass over textures picked by index found of a slot it took, as
/// told to the queue ([`HostHeap::texture_slots_told`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Told {
    /// Up to date ([`HostHeap::texture_slot_done`]): due again from frame
    /// `.0` with `.1` bytes of its memory there, or not until written.
    Done(Option<(u64, u64)>),
    /// Uploaded whole, looked at again ([`HostHeap::texture_slot_recheck`]):
    /// from frame, memory (address, bytes), fingerprint, looks, upload frame.
    Recheck(u64, (u64, u64), u64, u8, u64),
    /// Nothing to upload now ([`HostHeap::texture_slot_later`]): frame, most.
    Later(u64, u64),
    /// Unmapped placed texture (`VICTORY_TEX_SKIP=1`): retry once after 1 frame
    /// (unless `immediate`), then park in the dormant suffix until a state
    /// change wakes it (`frame, most, immediate`).
    ParkAway(u64, u64, bool),
    /// No room on the card ([`HostHeap::texture_slot_held`]): until frame.
    Held(u64),
}

/// The slots due, taken from the queue ([`TextureQueue::collect_due_and_census`]):
/// `(slot, write, checked_pos_or_NO_CHECKED)` of those looked at before
/// (or whole-upload rechecks under [`tex_order_on`]), `(slot, write)` of fresh
/// slots, the side table of [`Checked`] records, and (when [`tex_order_on`] is
/// active) separate urgent, expired-tabled, and unmapped-poll buckets.
#[derive(Default)]
struct Due {
    again: Vec<(u32, u64, u32)>,
    fresh: Vec<(u32, u64)>,
    checked: Vec<Checked>,
    urgent: Vec<(u32, u64, u32)>,
    tabled: Vec<(u32, u64)>,
    away: Vec<(u32, u64, u32, u8)>,
}

const _: () = assert!(std::mem::size_of::<(u32, u64, u32)>() == 16);
const _: () = assert!(std::mem::size_of::<(u32, u64)>() == 16);

/// Selects up to `need` items from `items` in `new_per_old : 1` newest-to-oldest
/// order (using `select_nth_unstable_by_key` when `items.len() > need`), matching
/// a full sort element-for-element while ensuring oldest entries never starve.
fn select_newest_oldest(items: &mut [(u32, u64)], need: usize, new_per_old: usize) -> Vec<(u32, u64)> {
    if need == 0 || items.is_empty() {
        return Vec::new();
    }
    let take = items.len().min(need);
    let mut out = Vec::with_capacity(take);
    if items.len() > need {
        let bot_n = need / (new_per_old + 1);
        let top_n = need - bot_n;
        items.select_nth_unstable_by_key(top_n, |e| std::cmp::Reverse(e.1));
        let (top, rest) = items.split_at_mut(top_n);
        top.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
        let bot: &mut [(u32, u64)] = if bot_n > 0 {
            rest.select_nth_unstable_by_key(bot_n, |e| e.1);
            let b = &mut rest[..bot_n];
            b.sort_unstable_by_key(|e| e.1);
            b
        } else {
            &mut []
        };
        let (mut ti, mut bi) = (0usize, 0usize);
        while ti < top_n || bi < bot_n {
            let take_top = (top_n - ti).min(new_per_old);
            out.extend_from_slice(&top[ti..ti + take_top]);
            ti += take_top;
            if bi < bot_n {
                out.push(bot[bi]);
                bi += 1;
            }
        }
    } else {
        items.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
        let (mut new, mut old) = (0usize, items.len());
        while new < old {
            let take_new = (old - new).min(new_per_old);
            out.extend_from_slice(&items[new..new + take_new]);
            new += take_new;
            if new < old {
                old -= 1;
                out.push(items[old]);
            }
        }
    }
    out
}

impl Due {
    fn clear_bounded(&mut self) {
        const CAP: usize = 65_536;
        self.again.clear();
        self.fresh.clear();
        self.checked.clear();
        self.urgent.clear();
        self.tabled.clear();
        self.away.clear();
        if self.again.capacity() > CAP { self.again.shrink_to(CAP); }
        if self.fresh.capacity() > CAP { self.fresh.shrink_to(CAP); }
        if self.checked.capacity() > CAP { self.checked.shrink_to(CAP); }
        if self.urgent.capacity() > CAP { self.urgent.shrink_to(CAP); }
        if self.tabled.capacity() > CAP { self.tabled.shrink_to(CAP); }
        if self.away.capacity() > CAP { self.away.shrink_to(CAP); }
    }

    fn ordered_reusing(&mut self, max: usize, prioritized: bool) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let mut order = Vec::new();
        let mut known = Vec::new();
        self.ordered_into(max, prioritized, &mut order, &mut known);
        self.clear_bounded();
        (order, known)
    }

    fn ordered_reusing_into(
        &mut self,
        max: usize,
        prioritized: bool,
        order: &mut Vec<(u32, u64)>,
        known: &mut Vec<Option<Checked>>,
    ) {
        self.ordered_into(max, prioritized, order, known);
        self.clear_bounded();
    }

    fn with_capacity(hints: [usize; 6], prioritized: bool) -> Self {
        Due {
            again: Vec::with_capacity(hints[0]),
            fresh: Vec::with_capacity(hints[1]),
            checked: Vec::with_capacity(hints[2]),
            urgent: if prioritized { Vec::with_capacity(hints[3]) } else { Vec::new() },
            tabled: if prioritized { Vec::with_capacity(hints[4]) } else { Vec::new() },
            away: if prioritized { Vec::with_capacity(hints[5]) } else { Vec::new() },
        }
    }

    /// Up to `max` of them, in the order [`TextureQueue::due`] serves them.
    #[cfg(test)]
    fn order(self, max: usize) -> Vec<(u32, u64)> {
        self.ordered(max).0
    }

    /// [`Due::order`], and beside it what [`TextureQueue::checked`] said of
    /// each when they were taken.
    #[cfg(test)]
    fn ordered(self, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        self.ordered_with(max, tex_order_on())
    }

    fn ordered_with(mut self, max: usize, prioritized: bool) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let mut order = Vec::new();
        let mut known = Vec::new();
        self.ordered_into(max, prioritized, &mut order, &mut known);
        (order, known)
    }

    fn ordered_into(
        &mut self,
        max: usize,
        prioritized: bool,
        order: &mut Vec<(u32, u64)>,
        known: &mut Vec<Option<Checked>>,
    ) {
        order.clear();
        known.clear();
        if max == 0 {
            return;
        }
        let Due { again, fresh, checked, urgent, tabled, away } = self;
        if !prioritized {
            // By the number of the write, counted over the run.
            if again.len() > max {
                again.select_nth_unstable_by_key(max, |e| std::cmp::Reverse(e.1));
                again.truncate(max);
            }
            again.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            let cap = (again.len() + fresh.len()).min(max);
            order.reserve(cap);
            known.reserve(cap);
            for &(index, write, checked_pos) in again.iter() {
                order.push((index, write));
                known.push((checked_pos != NO_CHECKED).then(|| checked[checked_pos as usize]));
            }
            let need = max - order.len();
            if need > 0 && !fresh.is_empty() {
                if fresh.len() > need {
                    // Only select the `top_n` newest and `bot_n` oldest entries
                    // instead of sorting the entire fresh backlog.
                    let top_n = need.div_ceil(2);
                    let bot_n = need / 2;
                    fresh.select_nth_unstable_by_key(top_n, |e| std::cmp::Reverse(e.1));
                    let (top, rest) = fresh.split_at_mut(top_n);
                    top.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
                    if bot_n > 0 {
                        rest.select_nth_unstable_by_key(bot_n, |e| e.1);
                        let bot = &mut rest[..bot_n];
                        bot.sort_unstable_by_key(|e| e.1);
                        for i in 0..bot_n {
                            order.push(top[i]);
                            order.push(bot[i]);
                        }
                    }
                    if top_n > bot_n {
                        order.push(top[bot_n]);
                    }
                } else {
                    fresh.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
                    let (mut new, mut old) = (0, fresh.len());
                    while new < old && order.len() < max {
                        order.push(fresh[new]);
                        new += 1;
                        if new < old && order.len() < max {
                            old -= 1;
                            order.push(fresh[old]);
                        }
                    }
                }
            }
            known.resize(order.len(), None);
            return;
        }

        // `VICTORY_TEX_ORDER=1` five-tier priority order with anti-starvation:
        // 0. `urgent`: returning (`FLAG_SOON`, `looks == 0`) and newly partial-mapped
        //    (`FLAG_MAPPED`, `looks == 0`) slots, newest write first.
        // 1. `fresh`: genuine unuploaded bindless writes & remaps, 7:1 newest:oldest.
        // 2. `tabled`: expired draw-table grace writes (`FLAG_TABLED`), 7:1 newest:oldest,
        //    interleaved 1 per 8 `fresh` (and reserved up to `rem / 10` at truncation)
        //    so Tier 2 never starves under sustained bursts or time-capped passes.
        // 3. `again`: already-uploaded whole rechecks (`FLAG_CHECKED`), newest first,
        //    interleaved 1 per 16 `fresh` / remaining `tabled` (and reserved up to
        //    `rem / 20` at truncation) so late `[12, 40, 120, 400]` rechecks never starve.
        // 4. `away`: previously unmapped / stalled polls (`looks > 0`), fewest looks
        //    first then newest write first.
        const NEW_PER_OLD: usize = 7;
        const FRESH_PER_TABLED: usize = 8;
        const TABLED_PER_RECHECK: usize = 16;

        let total = urgent.len() + fresh.len() + tabled.len() + again.len() + away.len();
        let cap = total.min(max);
        order.reserve(cap);
        known.reserve(cap);

        let urgent_n = urgent.len().min(max);
        let rem = max - urgent_n;
        let tabled_floor = tabled.len().min(rem / 10);
        let recheck_floor = again.len().min(rem / 20);
        let fresh_n = fresh.len().min(rem - tabled_floor - recheck_floor);
        let rem = rem - fresh_n;
        let tabled_n = tabled.len().min(rem - recheck_floor);
        let rem = rem - tabled_n;
        let again_n = again.len().min(rem);
        let away_n = away.len().min(rem - again_n);

        let resolve_checked = |pos: u32| (pos != NO_CHECKED).then(|| checked[pos as usize]);

        // Tier 0: urgent (newest write first).
        if urgent_n > 0 {
            if urgent.len() > urgent_n {
                urgent.select_nth_unstable_by_key(urgent_n, |e| std::cmp::Reverse(e.1));
                urgent.truncate(urgent_n);
            }
            urgent.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            for &(index, write, checked_pos) in urgent.iter() {
                order.push((index, write));
                known.push(resolve_checked(checked_pos));
            }
        }

        // Select bounded slices for Tiers 1, 2, 3, and 4.
        let fresh_ord = select_newest_oldest(fresh, fresh_n, NEW_PER_OLD);
        let tabled_ord = select_newest_oldest(tabled, tabled_n, NEW_PER_OLD);
        if again_n > 0 {
            if again.len() > again_n {
                again.select_nth_unstable_by_key(again_n, |e| std::cmp::Reverse(e.1));
                again.truncate(again_n);
            }
            again.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
        } else {
            again.clear();
        }
        if away_n > 0 {
            if away.len() > away_n {
                away.select_nth_unstable_by_key(away_n, |e| (e.3, std::cmp::Reverse(e.1)));
                away.truncate(away_n);
            }
            away.sort_unstable_by_key(|e| (e.3, std::cmp::Reverse(e.1)));
        } else {
            away.clear();
        }

        // Emit Tier 1 (`fresh`) with bounded Tier-2 (`tabled`, 1 per 8 fresh) and
        // Tier-3 (`recheck`, 1 per 16 fresh) interleaving so early time/byte-cap
        // stops never starve lower tiers.
        let (mut fi, mut ti, mut ai) = (0usize, 0usize, 0usize);
        let mut round = 0usize;
        while fi < fresh_ord.len() {
            let take_f = (fresh_ord.len() - fi).min(FRESH_PER_TABLED);
            for &item in &fresh_ord[fi..fi + take_f] {
                order.push(item);
                known.push(None);
            }
            fi += take_f;
            if ti < tabled_ord.len() {
                order.push(tabled_ord[ti]);
                known.push(None);
                ti += 1;
            }
            if round % 2 == 1 && ai < again.len() {
                let (index, write, checked_pos) = again[ai];
                order.push((index, write));
                known.push(resolve_checked(checked_pos));
                ai += 1;
            }
            round += 1;
        }

        // Emit remaining Tier 2 (`tabled`) with 1-per-16 Tier-3 (`recheck`) interleaving.
        while ti < tabled_ord.len() {
            let take_t = (tabled_ord.len() - ti).min(TABLED_PER_RECHECK);
            for &item in &tabled_ord[ti..ti + take_t] {
                order.push(item);
                known.push(None);
            }
            ti += take_t;
            if ai < again.len() {
                let (index, write, checked_pos) = again[ai];
                order.push((index, write));
                known.push(resolve_checked(checked_pos));
                ai += 1;
            }
        }

        // Emit remaining Tier 3 (`recheck`).
        for &(index, write, checked_pos) in &again[ai..] {
            order.push((index, write));
            known.push(resolve_checked(checked_pos));
        }

        // Emit Tier 4 (`away`).
        for &(index, write, checked_pos, _) in away.iter() {
            order.push((index, write));
            known.push(resolve_checked(checked_pos));
        }

        debug_assert_eq!(order.len(), cap);
        debug_assert_eq!(order.len(), known.len());
    }
}

impl TextureQueue {
    /// Position of `index` in `self.entries` if it is still the write the pass
    /// was handed.
    fn same_pos(&self, index: u32, write: u64) -> Option<usize> {
        let &pos = self.by_slot.get(&index)?;
        (self.entries[pos as usize].write == write).then_some(pos as usize)
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Entry> {
        let pos = self.same_pos(index, write)?;
        Some(&mut self.entries[pos])
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        let _ = self.done_if(index, write);
    }

    fn done_if(&mut self, index: u32, write: u64) -> bool {
        if self.same_pos(index, write).is_some() {
            self.take_out(index);
            true
        } else {
            false
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        self.later_with(index, write, frame, most, partial_forget());
    }

    fn later_with(&mut self, index: u32, write: u64, frame: u64, most: u64, forget: bool) {
        if let Some(mut pos) = self.same_pos(index, write) {
            let old = self.entries[pos];
            self.sub_count(&old);
            if pos >= self.active_len {
                pos = self.activate_pos(pos);
                self.entries[pos].flags &= !FLAG_DORMANT;
            }
            let e = &mut self.entries[pos];
            if forget && e.flags & FLAG_CHECKED != 0 {
                e.flags &= !FLAG_CHECKED;
                self.checked.remove(&index);
                self.marks.set_checked_count(self.checked.len());
                PARTIAL_FORGOTTEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            e.due = frame + (1u64 << e.looks.min(16)).min(most.max(1));
            e.looks = e.looks.saturating_add(1);
            let new = *e;
            self.add_count(&new);
            self.note_active_due(new.due);
        }
    }

    /// Parks an unmapped (`away`) placed-texture slot into the dormant suffix
    /// (`VICTORY_TEX_SKIP=1`). On its first look (`looks == 0`) with
    /// `!immediate`, backs off 1 frame via [`TextureQueue::later`] so any
    /// concurrent mapping finishes first; on `looks >= 1` (or `immediate`, e.g.
    /// address 0), moves it out of `entries[..active_len]` until a write,
    /// remap/alloc, or safety-net wake activates it.
    fn park_away_or_later(&mut self, index: u32, write: u64, frame: u64, most: u64, immediate: bool) {
        let Some(pos) = self.same_pos(index, write) else {
            return;
        };
        if !immediate && self.entries[pos].looks == 0 {
            self.later(index, write, frame, most);
            return;
        }
        let old = self.entries[pos];
        self.sub_count(&old);
        if old.flags & FLAG_CHECKED != 0 {
            self.checked.remove(&index);
            self.marks.set_checked_count(self.checked.len());
        }
        if old.flags & FLAG_MAPPED != 0 {
            self.mapped.remove(&index);
            self.marks.set_mapped_count(self.mapped.len());
        }
        let pos = if pos < self.active_len { self.park_pos(pos) } else { pos };
        let e = &mut self.entries[pos];
        e.due = u64::MAX;
        e.looks = e.looks.saturating_add(1).max(1);
        e.flags = FLAG_DORMANT;
        let new = *e;
        self.add_count(&new);
    }

    /// Safety net: wakes all dormant-away slots at `frame` (called if the
    /// global `REMAPPED` buffer ever drops ranges).
    fn wake_all_away(&mut self, frame: u64) -> usize {
        if self.active_len == self.entries.len() {
            return 0;
        }
        let woken = self.entries.len() - self.active_len;
        for pos in self.active_len..self.entries.len() {
            let e = &mut self.entries[pos];
            e.flags &= !FLAG_DORMANT;
            e.due = frame;
        }
        self.active_len = self.entries.len();
        self.note_active_due(frame);
        woken
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(pos) = self.same_pos(index, write) {
            let e = &mut self.entries[pos];
            e.due = e.due.max(due);
            self.held.insert(index, write);
            self.marks.set_held(true);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        if self.held.is_empty() {
            return 0;
        }
        let held = std::mem::take(&mut self.held);
        self.marks.set_held(false);
        let mut back = 0;
        for (index, write) in held {
            if let Some(mut pos) = self.same_pos(index, write) {
                if pos >= self.active_len {
                    pos = self.activate_pos(pos);
                    self.entries[pos].flags &= !FLAG_DORMANT;
                }
                let e = &mut self.entries[pos];
                e.due = e.due.min(frame);
                let due = e.due;
                self.note_active_due(due);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        self.partly_with(index, write, due, mapped, partial_forget());
    }

    fn partly_with(&mut self, index: u32, write: u64, due: u64, mapped: u64, forget: bool) {
        if let Some(mut pos) = self.same_pos(index, write) {
            let old = self.entries[pos];
            self.sub_count(&old);
            if pos >= self.active_len {
                pos = self.activate_pos(pos);
                self.entries[pos].flags &= !FLAG_DORMANT;
            }
            let e = &mut self.entries[pos];
            // A whole-upload fingerprint cannot describe a partial upload.
            if forget && e.flags & FLAG_CHECKED != 0 {
                e.flags &= !FLAG_CHECKED;
                self.checked.remove(&index);
                self.marks.set_checked_count(self.checked.len());
                PARTIAL_FORGOTTEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            e.due = due;
            e.looks = 0;
            e.flags = (e.flags & !FLAG_TABLED) | FLAG_MAPPED;
            let new = *e;
            self.mapped.insert(index, mapped.max(1));
            self.marks.set_mapped_count(self.mapped.len());
            self.add_count(&new);
            self.note_active_due(new.due);
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(mut pos) = self.same_pos(index, write) {
            let old = self.entries[pos];
            self.sub_count(&old);
            if pos >= self.active_len {
                pos = self.activate_pos(pos);
                self.entries[pos].flags &= !FLAG_DORMANT;
            }
            let e = &mut self.entries[pos];
            e.due = due;
            e.looks = 1;
            e.flags &= !FLAG_TABLED;
            if e.flags & FLAG_MAPPED != 0 {
                e.flags &= !FLAG_MAPPED;
                self.mapped.remove(&index);
                self.marks.set_mapped_count(self.mapped.len());
            }
            if print != 0 {
                e.flags |= FLAG_CHECKED;
                self.checked.insert(index, (at.0, at.1, print, looks, uploaded));
                self.marks.set_checked_count(self.checked.len());
            } else if e.flags & FLAG_CHECKED != 0 {
                e.flags &= !FLAG_CHECKED;
                self.checked.remove(&index);
                self.marks.set_checked_count(self.checked.len());
            }
            let new = *e;
            self.add_count(&new);
            self.note_active_due(new.due);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.checked.get(&index).copied()
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        self.marks.note_write(write);
        let due = self.entry(index).map_or(due, |e| e.due.min(due));
        self.put(index, Entry { due, written: frame, write, index, looks: 0, flags: 0 });
    }

    /// [`TextureQueue::changed`] of a slot given up as streamed out whose
    /// memory came back: taken first by the next pass that has it due
    /// ([`gone_neutral_on`]).
    fn changed_soon(&mut self, index: u32, frame: u64, due: u64) {
        self.changed(index, frame, due);
        if let Some(&pos) = self.by_slot.get(&index) {
            self.entries[pos as usize].flags |= FLAG_SOON;
        }
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.mapped.get(&index).copied().unwrap_or(0)
    }

    /// For the frame line (made with the slots due, by
    /// [`TextureQueue::collect_due_and_census`]): slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; the frames the oldest due one not uploaded yet has waited
    /// since its write; and the slots uploaded whole that wait for a look
    /// again ([`TextureQueue::recheck`]). (Those were counted as waiting
    /// for their memory, and their writes as the oldest: 19,023 of a
    /// cutscene's 19,277 "waiting for their memory" were such slots,
    /// coolfox-20261126-223059 17:02:04, where 1,700 looks in all had found
    /// memory not there.)
    fn census(&self, frame: u64) -> [u64; 6] {
        self.census_with(frame, tex_skip())
    }

    fn census_with(&self, frame: u64, skip: bool) -> [u64; 6] {
        if skip {
            let mut c = [self.entries.len() as u64, 0, self.counts[0], self.counts[1], 0, self.counts[2]];
            if self.active_len == 0 || frame < self.min_active_due.load(std::sync::atomic::Ordering::Relaxed) {
                return c;
            }
            let mut next_min = u64::MAX;
            for e in &self.entries[..self.active_len] {
                if e.due < next_min {
                    next_min = e.due;
                }
                if e.due <= frame {
                    c[1] += 1;
                    if e.flags & FLAG_CHECKED == 0 {
                        c[4] = c[4].max(frame.saturating_sub(e.written));
                    }
                }
            }
            self.min_active_due.store(next_min, std::sync::atomic::Ordering::Relaxed);
            return c;
        }
        census_slice(&self.entries, frame)
    }

    /// The pass serves slot `index` (as handed out with `write`) in
    /// `frame`: if it was not served before (not uploaded in part, not
    /// waiting for a look again), counted in [`SERVED`]: at its first look,
    /// by the frames it was due and not taken; after looks that found its
    /// memory not there, by the frames since its write.
    fn note_served(&self, index: u32, write: u64, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(e) = self.entry(index).filter(|e| e.write == write) else {
            return;
        };
        if e.flags & (FLAG_MAPPED | FLAG_CHECKED) != 0 {
            return;
        }
        let (which, frames) = if e.looks == 0 {
            (0, frame.saturating_sub(e.due.max(e.written)))
        } else {
            (3, frame.saturating_sub(e.written))
        };
        SERVED[which].fetch_add(1, Relaxed);
        SERVED[which + 1].fetch_add(frames, Relaxed);
        SERVED[which + 2].fetch_max(frames, Relaxed);
    }
}

/// Queue counts for `entries` at `frame` ([`TextureQueue::census`]), runnable
/// either under the lock or on a snapshot copy.
fn census_slice(entries: &[Entry], frame: u64) -> [u64; 6] {
    let mut c = [entries.len() as u64, 0, 0, 0, 0, 0];
    for e in entries {
        let mapped = e.flags & FLAG_MAPPED != 0;
        let again = e.flags & FLAG_CHECKED != 0;
        if mapped {
            c[3] += 1;
        } else if again {
            c[5] += 1;
        } else if e.looks > 0 {
            c[2] += 1;
        }
        if e.due <= frame {
            c[1] += 1;
            if !again {
                c[4] = c[4].max(frame.saturating_sub(e.written));
            }
        }
    }
    c
}

/// Which bucket in [`Due`] a deferred [`Checked`] lookup belongs to.
#[derive(Clone, Copy, Debug)]
enum DueBucket {
    Again,
    Urgent,
    Away,
}

/// The slots of `entries` due at `frame` into `due` (in their scan order), and
/// the queue's counts ([`TextureQueue::census`]). Hand-ported from FoxHound
/// `e10d6b4` (`readmet3xt-lab`, GPL-3.0-or-later) and hardened so deferred
/// lookups carry the entry's `write` generation for torn-read-free resolution.
///
/// Composes `VICTORY_QUEUE_SNAPSHOT`, `VICTORY_TEX_SKIP` (`base_counts` over
/// active prefix only), and `VICTORY_TEX_ORDER` (`prioritized` 5-tier buckets).
fn scan_due_with(
    entries: &[Entry],
    frame: u64,
    due: &mut Due,
    prioritized: bool,
    base_counts: Option<[u64; 6]>,
    mut checked: impl FnMut(u32) -> Option<Checked>,
    mut defer: Option<&mut Vec<(DueBucket, u32, u32, u64)>>,
) -> ([u64; 6], u64) {
    let mut c = base_counts.unwrap_or([entries.len() as u64, 0, 0, 0, 0, 0]);
    let count_all = base_counts.is_none();
    let mut next_min = u64::MAX;
    for e in entries {
        if e.due < next_min {
            next_min = e.due;
        }
        let mapped = e.flags & FLAG_MAPPED != 0;
        let again = e.flags & FLAG_CHECKED != 0;
        if count_all {
            if mapped {
                c[3] += 1;
            } else if again {
                c[5] += 1;
            } else if e.looks > 0 {
                c[2] += 1;
            }
        }
        if e.due <= frame {
            c[1] += 1;
            if !again {
                c[4] = c[4].max(frame.saturating_sub(e.written));
            }
            if !prioritized {
                if e.looks > 0 || mapped || e.flags & FLAG_SOON != 0 {
                    let checked_pos = if again && let Some(defer) = defer.as_deref_mut() {
                        defer.push((DueBucket::Again, due.again.len() as u32, e.index, e.write));
                        NO_CHECKED
                    } else if again {
                        if let Some(record) = checked(e.index) {
                            let pos = due.checked.len() as u32;
                            due.checked.push(record);
                            pos
                        } else {
                            NO_CHECKED
                        }
                    } else {
                        NO_CHECKED
                    };
                    due.again.push((e.index, e.write, checked_pos));
                } else {
                    due.fresh.push((e.index, e.write));
                }
            } else {
                let soon = e.flags & FLAG_SOON != 0;
                // Tier 0 (`urgent`) comes before `again` so a partial upload
                // after `recheck` (`mapped && looks == 0`, with `partial_forget`
                // off) stays urgent while preserving its `Checked` record, and
                // a `FLAG_SOON` slot whose memory was still absent (`looks > 0`)
                // drops to Tier 4 (`away`).
                if (soon || mapped) && e.looks == 0 {
                    let checked_pos = if again && let Some(defer) = defer.as_deref_mut() {
                        defer.push((DueBucket::Urgent, due.urgent.len() as u32, e.index, e.write));
                        NO_CHECKED
                    } else if again {
                        if let Some(record) = checked(e.index) {
                            let pos = due.checked.len() as u32;
                            due.checked.push(record);
                            pos
                        } else {
                            NO_CHECKED
                        }
                    } else {
                        NO_CHECKED
                    };
                    due.urgent.push((e.index, e.write, checked_pos));
                } else if again && !mapped {
                    let checked_pos = if let Some(defer) = defer.as_deref_mut() {
                        defer.push((DueBucket::Again, due.again.len() as u32, e.index, e.write));
                        NO_CHECKED
                    } else if let Some(record) = checked(e.index) {
                        let pos = due.checked.len() as u32;
                        due.checked.push(record);
                        pos
                    } else {
                        NO_CHECKED
                    };
                    due.again.push((e.index, e.write, checked_pos));
                } else if e.looks == 0 && !mapped {
                    if e.flags & FLAG_TABLED != 0 {
                        due.tabled.push((e.index, e.write));
                    } else {
                        due.fresh.push((e.index, e.write));
                    }
                } else {
                    let checked_pos = if again && let Some(defer) = defer.as_deref_mut() {
                        defer.push((DueBucket::Away, due.away.len() as u32, e.index, e.write));
                        NO_CHECKED
                    } else if again {
                        if let Some(record) = checked(e.index) {
                            let pos = due.checked.len() as u32;
                            due.checked.push(record);
                            pos
                        } else {
                            NO_CHECKED
                        }
                    } else {
                        NO_CHECKED
                    };
                    due.away.push((e.index, e.write, checked_pos, e.looks));
                }
            }
        }
    }
    (c, next_min)
}

/// Fills [`Checked`] records deferred by [`scan_due_with`] using `checked(index, write)`.
fn fill_checked_with(due: &mut Due, wanted: &[(DueBucket, u32, u32, u64)], mut checked: impl FnMut(u32, u64) -> Option<Checked>) {
    for &(bucket, pos, index, write) in wanted {
        if let Some(record) = checked(index, write) {
            let at = due.checked.len() as u32;
            match bucket {
                DueBucket::Again => due.again[pos as usize].2 = at,
                DueBucket::Urgent => due.urgent[pos as usize].2 = at,
                DueBucket::Away => due.away[pos as usize].2 = at,
            }
            due.checked.push(record);
        }
    }
}

#[cfg(test)]
fn scan_due(
    entries: &[Entry],
    frame: u64,
    due: &mut Due,
    checked: impl FnMut(u32) -> Option<Checked>,
    defer: Option<&mut Vec<(u32, u32, u64)>>,
) -> [u64; 6] {
    if let Some(defer) = defer {
        let mut typed = Vec::new();
        let (c, _) = scan_due_with(entries, frame, due, false, None, checked, Some(&mut typed));
        defer.extend(typed.into_iter().map(|(_, pos, idx, w)| (pos, idx, w)));
        c
    } else {
        scan_due_with(entries, frame, due, false, None, checked, None).0
    }
}

/// Fills [`Checked`] records deferred by [`scan_due`] (`wanted`: `(again_pos,
/// slot_index, entry_write)`) using `checked(index, write)`.
#[cfg(test)]
fn fill_checked(due: &mut Due, wanted: &[(u32, u32, u64)], mut checked: impl FnMut(u32, u64) -> Option<Checked>) {
    for &(pos, index, write) in wanted {
        if let Some(record) = checked(index, write) {
            due.again[pos as usize].2 = due.checked.len() as u32;
            due.checked.push(record);
        }
    }
}

/// Deferred [`TextureQueue`] update buffered by [`QueueBatch`] to amortize
/// `WRITE` lock acquisitions across bulk descriptor mirroring loops.
#[derive(Clone, Copy, Debug)]
enum QueueOp {
    Write { index: u32, state: u32, frame: u64, due: u64, seen: bool },
    /// Conditional removal guarded by the `write` number and per-slot `state`
    /// observed under the slot's [`Made`] lock so a concurrent newer write is
    /// never clobbered.
    RemoveIf { index: u32, state: u32, write: u64, frame: u64 },
}

impl QueueOp {
    fn index(self) -> u32 {
        match self {
            QueueOp::Write { index, .. } | QueueOp::RemoveIf { index, .. } => index,
        }
    }
}

/// Per-loop buffer of [`TextureQueue`] `WRITE` operations flushed under a
/// single lock acquisition once the batch limit is reached or when flushed
/// explicitly (prefer [`QueueFlusher`] so early returns always flush).
/// Linearizable concurrent batching via `slot_state` hand-ported from upstream
/// `029e24a8b` (`qlfu`) and batch-size scaling from `9fdfa31ca` (`danielibabet`,
/// GPL-3.0-or-later).
#[derive(Default)]
pub(crate) struct QueueBatch {
    ops: Vec<QueueOp>,
    /// 256-bit bloom filter of `(index & 255)` for buffered ops: zero false
    /// positives for sequential ranges up to [`Self::LIMIT_OPT`].
    seen_bits: [u64; 4],
    /// Optional explicit flush threshold (0: use [`Self::limit`]).
    #[cfg(test)]
    limit_override: usize,
}

impl QueueBatch {
    const LIMIT: usize = 64;
    const LIMIT_OPT: usize = 256;
    const VERIFY_CHUNK: usize = 64;

    fn limit(&self) -> usize {
        #[cfg(test)]
        if self.limit_override != 0 {
            return self.limit_override;
        }
        if queue_snapshot_active() { Self::LIMIT_OPT } else { Self::LIMIT }
    }

    fn has_slot(&self, index: u32) -> bool {
        let word = ((index >> 6) & 3) as usize;
        let bit = 1u64 << (index & 63);
        self.seen_bits[word] & bit != 0 && self.ops.iter().any(|op| op.index() == index)
    }

    fn note_seen(&mut self, index: u32) {
        let word = ((index >> 6) & 3) as usize;
        self.seen_bits[word] |= 1u64 << (index & 63);
    }

    fn push(&mut self, host: &HostHeap, op: QueueOp) {
        self.note_seen(op.index());
        self.ops.push(op);
        if self.ops.len() >= self.limit() {
            self.flush(host);
        }
    }

    fn apply(&mut self, textures: &mut TextureQueue, slot_state: &[std::sync::atomic::AtomicU32]) {
        use std::sync::atomic::Ordering::{Acquire, SeqCst};
        #[derive(Clone, Copy)]
        enum Applied {
            Write { index: u32, state: u32, write: u64 },
            Remove { index: u32, state: u32, frame: u64 },
        }
        let verify = |applied: &mut [Option<Applied>; Self::VERIFY_CHUNK], count: &mut usize, textures: &mut TextureQueue| {
            if *count == 0 {
                return;
            }
            std::sync::atomic::fence(SeqCst);
            for item in applied[..*count].iter().flatten().copied() {
                match item {
                    Applied::Write { index, state, write } => {
                        if let Some(a) = slot_state.get(index as usize) {
                            let after = a.load(Acquire);
                            if after != state && after & 1 == 0 {
                                textures.done(index, write);
                            }
                        }
                    }
                    Applied::Remove { index, state, frame } => {
                        if let Some(a) = slot_state.get(index as usize) {
                            let after = a.load(Acquire);
                            if after != state && after & 1 != 0 {
                                textures.written(index, frame, 0, false);
                            }
                        }
                    }
                }
            }
            *count = 0;
        };
        self.seen_bits = [0; 4];
        let mut applied = [None; Self::VERIFY_CHUNK];
        let mut count = 0usize;
        for op in self.ops.drain(..) {
            let atom = slot_state.get(op.index() as usize);
            match op {
                QueueOp::Write { index, state, frame, due, seen } => {
                    if atom.is_some_and(|a| a.load(Acquire) != state) {
                        continue;
                    }
                    if let Some(write) = textures.written_returning(index, frame, due, seen)
                        && atom.is_some()
                    {
                        applied[count] = Some(Applied::Write { index, state, write });
                        count += 1;
                    }
                }
                QueueOp::RemoveIf { index, state, write, frame } => {
                    if atom.is_some_and(|a| a.load(Acquire) != state) {
                        continue;
                    }
                    if textures.done_if(index, write) && atom.is_some() {
                        applied[count] = Some(Applied::Remove { index, state, frame });
                        count += 1;
                    }
                }
            }
            if count == Self::VERIFY_CHUNK {
                verify(&mut applied, &mut count, textures);
            }
        }
        verify(&mut applied, &mut count, textures);
    }

    pub(crate) fn flush(&mut self, host: &HostHeap) {
        if self.ops.is_empty() {
            return;
        }
        let mut textures = host.queue(super::queue_site::WRITE);
        self.apply(&mut textures, &host.slot_state);
    }
}

/// Scoped guard pairing a [`QueueBatch`] with its [`HostHeap`], flushing any
/// buffered queue ops automatically on drop.
pub(crate) struct QueueFlusher<'a> {
    host: &'a HostHeap,
    batch: QueueBatch,
}

impl<'a> QueueFlusher<'a> {
    pub(crate) fn new(host: &'a HostHeap) -> Self {
        QueueFlusher { host, batch: QueueBatch::default() }
    }

    pub(crate) fn new_unpublished(host: &'a mut HostHeap) -> Self {
        QueueFlusher { host, batch: QueueBatch::default() }
    }

    pub(crate) fn same_host(&self, host: &HostHeap) -> bool {
        std::ptr::eq(self.host, host)
    }

    pub(crate) fn mirror(&mut self, index: u32, handle: u64, for_draw: bool) -> Option<HeldView> {
        self.host.mirror_batched(index, handle, for_draw, &mut self.batch)
    }

    pub(crate) fn mirror_tabled(&mut self, index: u32, handle: u64) -> Option<(HeldView, bool)> {
        self.host.mirror_tabled_batched(index, handle, &mut self.batch)
    }
}

impl Drop for QueueFlusher<'_> {
    fn drop(&mut self) {
        self.batch.flush(self.host);
    }
}

/// Per-pass publisher for `VICTORY_TEX_PUB_BATCH=1`: batches neutral template
/// `CopyDescriptors` writes, deferred command-list flips (one `defer_host`
/// closure + O(1) batch map entry per pass), and `TextureQueue` updates from
/// `at_once` / `show_later`. Automatically flushes on drop.
pub(crate) struct PublishBatch<'a> {
    host: &'a HostHeap,
    list: &'a crate::host::HostList,
    neutrals: Vec<(u32, u64, u64, u8)>,
    flips: Vec<Flip>,
    queue_batch: QueueBatch,
}

impl<'a> PublishBatch<'a> {
    const NEUTRAL_LIMIT: usize = 64;

    pub(crate) fn new(host: &'a HostHeap, list: &'a crate::host::HostList) -> Self {
        Self {
            host,
            list,
            neutrals: Vec::with_capacity(Self::NEUTRAL_LIMIT),
            flips: Vec::with_capacity(64),
            queue_batch: QueueBatch::default(),
        }
    }

    pub(crate) fn show_after(&mut self, index: u32, handle: u64, uploaded: Option<u64>) {
        if self.host.show_later_batched(index, handle, uploaded, self) {
            self.push_flip(index, handle, uploaded, Some(crate::frame::current()));
        }
    }

    pub(crate) fn flip(&mut self, index: u32, handle: u64, uploaded: Option<u64>) {
        self.push_flip(index, handle, uploaded, None);
    }

    pub(crate) fn show_ahead(&mut self, job: &crate::texture::ahead::Job, index: u32, handle: u64, uploaded: Option<u64>) {
        if self.host.show_later_batched(index, handle, uploaded, self) {
            let heap = std::ptr::from_ref(self.host) as usize;
            let key = HostHeap::flip_key(handle, uploaded);
            let flip = Flip { after: 0, heap, index, handle, key, late: Some(crate::frame::current()) };
            register_ahead_flip(job, flip);
        }
    }

    pub(crate) fn mirror(&mut self, index: u32, handle: u64, for_draw: bool) -> Option<HeldView> {
        self.host.mirror_batched(index, handle, for_draw, &mut self.queue_batch)
    }

    fn push_flip(&mut self, index: u32, handle: u64, uploaded: Option<u64>, late: Option<u64>) {
        let heap = std::ptr::from_ref(self.host) as usize;
        let key = HostHeap::flip_key(handle, uploaded);
        self.flips.push(Flip { after: 0, heap, index, handle, key, late });
    }

    /// Commits buffered neutral template writes in one `CopyDescriptors` call
    /// under ascending `Made` stripe locks and retires replaced resources once.
    pub(crate) fn flush_neutrals(&mut self) {
        if self.neutrals.is_empty() {
            return;
        }
        let (Some(host_dev), Some(tpl)) = (host(), templates()) else {
            self.neutrals.clear();
            return;
        };
        let mut items = std::mem::take(&mut self.neutrals);
        // Sort stably by (stripe, index); if the same slot appeared twice, keep the last.
        items.sort_by_key(|&(index, ..)| (index as usize % Made::LOCKS, index));
        let mut deduped: Vec<(u32, u64, u64, u8)> = Vec::with_capacity(items.len());
        for item in items {
            if let Some(last) = deduped.last_mut()
                && last.0 == item.0
            {
                *last = item;
            } else {
                deduped.push(item);
            }
        }
        let mut stripes: Vec<usize> = deduped.iter().map(|&(idx, ..)| idx as usize % Made::LOCKS).collect();
        stripes.dedup();
        let mut dsts = Vec::with_capacity(deduped.len());
        let mut srcs = Vec::with_capacity(deduped.len());
        let mut retired = Vec::new();
        {
            let _guards: Vec<_> = stripes.iter().map(|&s| self.host.made.lock_stripe(s)).collect();
            let mut valid = Vec::with_capacity(deduped.len());
            for (index, handle, key, tid) in deduped {
                if self.host.made.get(index) != Some(0) || record_key(handle) != key {
                    continue;
                }
                if self.host.template_of(index) == tid {
                    TEX_PUB_STATS[2].fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if let Some(table) = &self.host.mark_views {
                    table.write(index, victory_shader::emit::MARK_SINK_ENTRY);
                }
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.host.written.get(index as usize) {
                    written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
                }
                dsts.push(self.host.cpu(index));
                srcs.push(tpl.handle(tid));
                if let Some(made_twin) = self.host.twins.get(index as usize)
                    && made_twin.swap(false, Ordering::Relaxed)
                {
                    if let Some(table) = &self.host.mark_views {
                        table.write(self.host.raw + index, victory_shader::emit::MARK_SINK_ENTRY);
                    }
                    dsts.push(self.host.cpu(self.host.raw + index));
                    srcs.push(tpl.handle(TID_NULL_BUF));
                }
                valid.push((index, tid));
            }
            copy_descriptors_batch(&host_dev.device, &dsts, &srcs, self.host.step as usize);
            for (index, tid) in valid {
                self.host.set_template(index, tid);
                self.host.swap_kept_ref_into(index, template_kept(tid, tpl.has_neutral), &mut retired);
            }
        }
        if !retired.is_empty() {
            crate::host::retire_resources(retired);
        }
    }

    /// Registers all buffered deferred flips onto `self.list` with a single
    /// `PENDING_LIST_FLIP_BATCHES` insert and a single `list.defer_host` closure.
    pub(crate) fn flush_flips(&mut self) {
        if self.flips.is_empty() {
            return;
        }
        let flips = std::mem::take(&mut self.flips);
        let heap = std::ptr::from_ref(self.host) as usize;
        let id = PENDING_BATCH_FLAG | NEXT_PENDING_FLIP.fetch_add(1, Ordering::Relaxed);
        let origin = (std::ptr::from_ref(self.list) as usize, self.list.epoch());
        {
            let mut batches = PENDING_LIST_FLIP_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
            batches.insert(id, PendingFlipBatch { origin, heap, flips });
            PENDING_BATCH_COUNT.store(batches.len(), Ordering::Release);
        }
        struct PendingBatchGuard(u64);
        impl PendingBatchGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingBatchGuard {
            fn drop(&mut self) {
                remove_pending_flip_batch(self.0);
            }
        }
        let guard = PendingBatchGuard(id);
        self.list.defer_host(move || {
            let Some(mut flips) = take_pending_flip_batch(guard.id()) else {
                return;
            };
            let after = crate::host::submissions().0;
            for f in &mut flips {
                f.after = after;
            }
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).extend(flips);
        });
    }

    pub(crate) fn flush_queue(&mut self) {
        self.queue_batch.flush(self.host);
    }
}

impl Drop for PublishBatch<'_> {
    fn drop(&mut self) {
        self.flush_neutrals();
        self.flush_flips();
        self.flush_queue();
    }
}

/// Slots of textures picked by index the pass served for the first time,
/// since the last 5-second line: at their first look, with the frames they
/// had been due before the pass took them (in all, and the most); after
/// looks that found their memory not there, with the frames since their
/// write (in all, and the most). ([`TextureQueue::note_served`].)
pub(crate) static SERVED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// FirstElement is a 64-bit dword index. Only NumElements can be shortened.
#[derive(Clone, Copy)]
struct RawRange {
    first: u64,
    elements: u32,
}

/// Why a request lost part of its range, for the counters below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The start is at a position with no complete dword left.
    Past,
    /// The buffer width or the 32-bit element count shortened the view.
    Length,
    /// The title named less than a dword: one element, as before this guard.
    Short,
    /// The start is not on the 16 bytes a raw view needs.
    Unaligned,
}

fn raw_range(size: u64, offset: u64, len: u64) -> (Option<RawRange>, Option<Cut>) {
    let words = size / 4;
    if !offset.is_multiple_of(16) {
        return (None, Some(Cut::Unaligned));
    }
    let asked = offset / 4;
    if asked >= words {
        return (None, Some(Cut::Past));
    }
    let avail = words - asked;
    // A length under a dword made one element before this guard. The floor is
    // kept because nothing was gathered about why the title would ask for less
    // than a dword; the buffer's end still caps it.
    let want = (len / 4).max(1);
    let elements = want.min(avail).min(u64::from(u32::MAX));
    let cut = if elements < want {
        Some(Cut::Length)
    } else if len < 4 {
        Some(Cut::Short)
    } else {
        None
    };
    (
        Some(RawRange {
            first: asked,
            elements: elements as u32,
        }),
        cut,
    )
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
static RAW_SRV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RAW_UAV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS].map(|cuts| cuts.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }
    range
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element (for buffer views) and typed integer format bits (for
/// both typed buffer views and integer texture views), decoded in a single
/// pass over the view descriptor. Texture views return `(None, kind)` so
/// `SLOT_STRIDES` reports `VIEW_INTEGER` / `VIEW_SIGNED` for `R32_UINT` /
/// packed `R9G9B9E5` UAVs without marking them as buffer slots.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let int_kind = |format: u32| match crate::resource::pc_format(format) {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    let Some((stride, raw, format)) = view_elements(view) else {
        let format = match view {
            View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => d[0],
            View::Placed(_, resource, d) => {
                if d[0] != 0 {
                    d[0]
                } else {
                    resource[8]
                }
            }
            _ => 0,
        };
        return (None, int_kind(format));
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw { int_kind(format) } else { 0 };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

pub(super) fn twin_clear() -> bool {
    crate::asked_for!("VICTORY_TWIN_CLEAR")
}

// Unwritten listed twins copied and copies prevented, per log interval.
pub(super) static LIST_TWIN_COPIES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host.next.lock().unwrap_or_else(|e| e.into_inner()).1.get((index - host.count) as usize).copied();
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
static VIEW_LIMIT_PROBED: std::sync::Once = std::sync::Once::new();

fn probe_view_limit_with_device(device: &ID3D12Device) {
    let fits = |count: u32| {
        // SAFETY: plain heap creation; the heap is released at once.
        let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: count,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        };
        made.is_ok()
    };
    let twins = raw_twins() && fits(2 * RAW_TWINS);
    if twins {
        victory_shader::emit::set_raw_views(RAW_TWINS);
    }
    // (The twins lie past the null slot.)
    let views = if twins {
        RAW_TWINS
    } else if fits(UNCAPPED_VIEWS) {
        UNCAPPED_VIEWS
    } else {
        PORTABLE_VIEWS
    };
    tracing::info!(
        views,
        raw_twins = twins,
        "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
    );
    victory_shader::emit::set_view_heap_limit(views - 1);
}

pub(crate) fn probe_view_limit() {
    if VIEW_LIMIT_PROBED.is_completed() {
        return;
    }
    // Call `host()` OUTSIDE `VIEW_LIMIT_PROBED.call_once`: `host()` invokes
    // `long_frames::log_startup_header(host)` -> `shader_cache::translation()` ->
    // `probe_view_limit()` re-entrantly on first open, which would self-deadlock
    // `VIEW_LIMIT_PROBED` if `shader_cache::translation()` ran before `host()`.
    let Some(host) = host() else { return };
    VIEW_LIMIT_PROBED.call_once(|| {
        probe_view_limit_with_device(&host.device);
    });
}

/// Lightweight host probe for `victory shader-key`: shares [`VIEW_LIMIT_PROBED`]
/// with [`probe_view_limit`] so `shader_cache::translation()` computes the
/// exact host-dependent hash without opening a full [`Host`].
pub(crate) fn probe_host_lightweight() {
    VIEW_LIMIT_PROBED.call_once(|| {
        if let Some(host) = crate::host::host_made() {
            probe_view_limit_with_device(&host.device);
            return;
        }
        let Some(device) = crate::host::create_probe_device() else { return };
        probe_view_limit_with_device(&device);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Maximum dynamic slots permitted on a host view heap capped at
/// [`PORTABLE_VIEWS`] (`1_000_000`, e.g. NVIDIA where `null == 999_999`):
/// `524_288`, leaving at least `475_711` title descriptor slots and ensuring
/// `null - extra` can never underflow.
const PORTABLE_DYNAMIC_CAP: u32 = DYNAMIC << 1;

fn dynamic_slots_override() -> Option<u32> {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// Pure dynamic-slot sizing for a heap of `count` title slots whose null
/// sentinel is `null` (`0`: unprobed) and optional explicit
/// `VICTORY_DYNAMIC_SLOTS` override (`requested`).
///
/// Returns `(extra, clamped_override)` where `clamped_override` is true if an
/// explicit override exceeded the safe cap within [`PORTABLE_VIEWS`].
fn dynamic_slots_for(count: u32, null: u32, requested: Option<u32>) -> (u32, bool) {
    if null == 0 {
        let extra = requested.map_or(DYNAMIC, |req| req.clamp(DYNAMIC, DYNAMIC << 2));
        return (extra, false);
    }
    if null < PORTABLE_VIEWS {
        // On NVIDIA (`probe_view_limit` -> `PORTABLE_VIEWS = 1_000_000`),
        // `null == PORTABLE_VIEWS - 1 == 999_999 < PORTABLE_VIEWS`. Honoring
        // explicit `VICTORY_DYNAMIC_SLOTS` within `PORTABLE_DYNAMIC_CAP`
        // avoids hard-capping dynamic slots at 262,144.
        let ceiling = PORTABLE_DYNAMIC_CAP.min(null.saturating_sub(1));
        let floor = DYNAMIC.min(ceiling);
        return match requested {
            Some(req) => (req.clamp(floor, ceiling), req > ceiling),
            None => {
                // Without an explicit override, never shrink title slots below
                // `count`, while still granting unused headroom up to `ceiling`
                // (even count so dynamic pairs stay aligned).
                let spare = (null.saturating_sub(count) & !1).min(ceiling);
                (spare.max(floor), false)
            }
        };
    }
    let most = requested.unwrap_or(DYNAMIC << 2);
    let ceiling = null.saturating_sub(1);
    let extra = null.saturating_sub(count).min(most).max(DYNAMIC).min(ceiling);
    (extra, false)
}

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many on uncapped hosts, and up to
/// [`PORTABLE_DYNAMIC_CAP`] on [`PORTABLE_VIEWS`]-capped hosts when requested
/// via `VICTORY_DYNAMIC_SLOTS` or when `count` leaves headroom.
fn dynamic_slots(count: u32, null: u32, requested: Option<u32>) -> u32 {
    let (extra, clamped) = dynamic_slots_for(count, null, requested);
    if clamped {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                requested = requested.unwrap_or(0),
                capped = extra,
                null,
                "VICTORY_DYNAMIC_SLOTS capped within PORTABLE_VIEWS to preserve title descriptor slots"
            );
        });
    }
    extra
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        Self::new_with(sampler, count, None, dynamic_slots_override())
    }

    fn new_with(
        sampler: bool,
        count: u32,
        null_override: Option<u32>,
        requested_dynamic: Option<u32>,
    ) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler && null_override.is_none() {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            null_override.unwrap_or_else(victory_shader::emit::view_heap_limit)
        };
        let raw = if sampler || null_override.is_some() {
            0
        } else {
            victory_shader::emit::raw_views()
        };
        let extra = if sampler {
            0
        } else {
            dynamic_slots(count, null, requested_dynamic)
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                let fitted = null - extra;
                tracing::warn!(
                    count,
                    fitted,
                    dynamic = extra,
                    "host view heap capped at {size} ({fitted} title + {extra} dynamic slots); views past {fitted} read a null slot"
                );
                fitted
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let local_keep_ref = keep_ref_local_on() && extra > 0;
        let desc_fast = super::desc_slot_fast();
        let marks = std::sync::Arc::new(QueueMarks::new(if sampler { 0 } else { count as usize }));
        let h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            template_state: (0..if !sampler && tex_pub_batch() { count } else { 0 })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            waiting_ready_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            away: Mutex::default(),
            away_len: std::sync::atomic::AtomicUsize::new(0),
            gone_slots: Mutex::default(),
            kept: (0..if local_keep_ref { count } else { count + extra }).map(|_| Mutex::new(None)).collect(),
            dynamic_identity: (0..if !local_keep_ref && crate::host::retire_batch_on() { extra } else { 0 })
                .map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            dynamic_kept: (0..if local_keep_ref { extra } else { 0 })
                .map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            dynamic_refs: local_keep_ref.then(|| std::sync::Arc::new(keep_ref_local::DynamicRefTable::new())),
            next: Mutex::new((0, vec![false; extra as usize])),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            mark_views: (!sampler && crate::write_marks::marks_live())
                .then(|| crate::write_marks::MarkViews::new(size))
                .flatten(),
            size,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: std::sync::RwLock::new(TextureQueue::with_marks(marks.clone())),
            marks,
            slot_state: (0..if sampler { 0 } else { count as usize })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            due_hints: [const { std::sync::atomic::AtomicUsize::new(0) }; 6],
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
            // A new heap has no slots the history so far could be about.
            remap_cursor: Mutex::new(if remap_every_heap() {
                REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).latest
            } else {
                0
            }),
            last_remap_dropped: std::sync::atomic::AtomicU64::new(STALE[2].load(Ordering::Relaxed)),
            tlas_slots: Mutex::new(std::collections::HashMap::new()),
            has_tlas_slots: std::sync::atomic::AtomicBool::new(false),
            alias_cast_gen: std::sync::atomic::AtomicU64::new(0),
            alias_cast_slots: Mutex::new(Vec::new()),
            desc_fast,
            ingress: (!sampler && desc_fast).then(|| Box::new(QueueIngress::new())),
            kept_bits: (!sampler && desc_fast).then(|| Slots::new(count as usize)),
            clear_epoch: (0..if !sampler && desc_defer_clear() { count as usize } else { 0 })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            deferred_clears: Mutex::new(DeferredClearQueue::default()),
            deferred_clear_min_after: std::sync::atomic::AtomicU64::new(u64::MAX),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        } else if !h.template_state.is_empty() {
            for s in &h.template_state {
                s.store(TID_NULL_2D, std::sync::atomic::Ordering::Relaxed);
            }
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// The queue of textures picked by index, locked exclusively by place `site`
/// (`super::queue_site`): for the places that hold it for many slots at a
/// time, how long it was held is counted when it is let go.
struct QueueGuard<'a> {
    queue: std::sync::RwLockWriteGuard<'a, TextureQueue>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for QueueGuard<'_> {
    type Target = TextureQueue;
    fn deref(&self) -> &TextureQueue {
        &self.queue
    }
}

impl std::ops::DerefMut for QueueGuard<'_> {
    fn deref_mut(&mut self) -> &mut TextureQueue {
        &mut self.queue
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            super::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Shared read guard for read-only [`TextureQueue`] paths when
/// `VICTORY_QUEUE_SNAPSHOT=1` is enabled.
struct QueueReadGuard<'a> {
    queue: std::sync::RwLockReadGuard<'a, TextureQueue>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for QueueReadGuard<'_> {
    type Target = TextureQueue;
    fn deref(&self) -> &TextureQueue {
        &self.queue
    }
}

impl Drop for QueueReadGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            super::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl HostHeap {
    /// The queue of textures picked by index, locked exclusively by place `site`
    /// (`super::queue_site`); the lock taken, a wait for it, and how long
    /// the places that hold it for many slots held it are counted
    /// (`super::LOCK_WAITS`, `super::QUEUE_LOCK`).
    fn queue(&self, site: usize) -> QueueGuard<'_> {
        use super::queue_site::{DUE, MADE_DUE, STALE};
        use std::sync::atomic::Ordering::Relaxed;
        let queue = match self.textures.try_write() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let queue = self.textures.write().unwrap_or_else(|e| e.into_inner());
                super::QUEUE_LOCK[1][site].fetch_add(super::waited(0, started), Relaxed);
                queue
            }
        };
        super::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        QueueGuard { queue, held }
    }

    /// The queue of textures picked by index, locked shared (read-only) by place
    /// `site` (`super::queue_site`), with the same wait/take/hold accounting.
    fn queue_read(&self, site: usize) -> QueueReadGuard<'_> {
        use super::queue_site::{DUE, MADE_DUE, STALE};
        use std::sync::atomic::Ordering::Relaxed;
        let queue = match self.textures.try_read() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let queue = self.textures.read().unwrap_or_else(|e| e.into_inner());
                super::QUEUE_LOCK[1][site].fetch_add(super::waited(0, started), Relaxed);
                queue
            }
        };
        super::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        QueueReadGuard { queue, held }
    }

    /// Acquires `self.queue(site)` and drains any pending sharded [`QueueIngress`]
    /// updates so the caller observes all causally prior `WRITE`/`TABLE`/`STALE` ops.
    fn queue_drained(&self, site: usize) -> QueueGuard<'_> {
        let mut guard = self.queue(site);
        if let Some(ingress) = &self.ingress {
            guard.apply_ingress(ingress);
        }
        guard
    }

    /// Whether the queue holds title slot `index`, by its marks
    /// ([`QueueMarks`]), without its lock; `None`: ask the queue (the marks
    /// are not used, or do not reach the slot).
    fn queued(&self, index: u32) -> Option<bool> {
        if !queue_marks() {
            return None;
        }
        if self.ingress.is_some() {
            return self.marks.fast_queued(index);
        }
        self.marks.get(index).map(|write| write != 0)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        let starts = (cursor..end).chain(0..second_end);
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts.take(if enough { usize::MAX } else { 0 }) {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % end) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Descriptor handle stride in bytes for this heap.
    #[inline]
    pub(crate) fn step(&self) -> usize {
        self.step as usize
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Write marks: the mark entries of this heap's slots, if it has them.
    pub(crate) fn mark_views(&self) -> Option<&crate::write_marks::MarkViews> {
        self.mark_views.as_ref()
    }

    /// [`HostHeap::mark_views`] made for a test, whatever the switch.
    #[cfg(test)]
    fn with_mark_views(mut self) -> Self {
        self.mark_views = crate::write_marks::MarkViews::new(self.size);
        self
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 6]) {
        let (order, _, census) = self.texture_slots_due_known(frame, max);
        (order, census)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]); beside each slot what
    /// [`TextureQueue::checked`] said of it then, read in the same take of
    /// the lock (the pass asked it slot by slot, under the lock each time);
    /// and the queue's counts ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due_known(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        self.texture_slots_due_known_with(frame, max, queue_snapshot_active())
    }

    /// Zero-alloc variant of [`Self::texture_slots_due_known`] reusing caller-provided
    /// `order` and `known` buffers across passes (`VICTORY_DESC_SLOT_FAST=1`).
    pub(crate) fn texture_slots_due_known_into(
        &self,
        frame: u64,
        max: usize,
        order: &mut Vec<(u32, u64)>,
        known: &mut Vec<Option<Checked>>,
    ) -> [u64; 6] {
        order.clear();
        known.clear();
        let skip = tex_skip() || self.desc_fast;
        if max == 0 {
            return self.queue_drained(super::queue_site::DUE).census_with(frame, skip);
        }
        let prioritized = tex_order_on();
        thread_local! {
            static DUE_SCRATCH: std::cell::RefCell<Due> = std::cell::RefCell::new(Due::default());
        }
        DUE_SCRATCH.with_borrow_mut(|due| {
            due.clear_bounded();
            let census = {
                let textures = self.queue_drained(super::queue_site::DUE);
                textures.collect_due_and_census_mode(frame, due, skip, prioritized)
            };
            due.ordered_reusing_into(max, prioritized, order, known);
            census
        })
    }

    fn texture_slots_due_known_with(
        &self,
        frame: u64,
        max: usize,
        snapshot: bool,
    ) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        let fast = self.desc_fast;
        if snapshot && !fast && queue_marks() && self.marks.len() == 0 {
            return (Vec::new(), Vec::new(), [0; 6]);
        }
        let skip = tex_skip() || fast;
        if max == 0 {
            let census = if fast {
                self.queue_drained(super::queue_site::DUE).census_with(frame, skip)
            } else if snapshot {
                thread_local! {
                    static CENSUS_ENTRIES: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                CENSUS_ENTRIES.with_borrow_mut(|entries| {
                    if skip {
                        match self.queue_read(super::queue_site::DUE).copy_active_entries(frame, entries) {
                            Err(c) => c,
                            Ok(mut c) => {
                                for e in entries.iter() {
                                    if e.due <= frame {
                                        c[1] += 1;
                                        if e.flags & FLAG_CHECKED == 0 {
                                            c[4] = c[4].max(frame.saturating_sub(e.written));
                                        }
                                    }
                                }
                                c
                            }
                        }
                    } else {
                        self.queue_read(super::queue_site::DUE).copy_entries(entries);
                        census_slice(entries, frame)
                    }
                })
            } else {
                self.queue(super::queue_site::DUE).census_with(frame, skip)
            };
            return (Vec::new(), Vec::new(), census);
        }
        let prioritized = tex_order_on();
        if fast {
            thread_local! {
                static DUE_SCRATCH: std::cell::RefCell<Due> = std::cell::RefCell::new(Due::default());
            }
            return DUE_SCRATCH.with_borrow_mut(|due| {
                due.clear_bounded();
                let census = {
                    let textures = self.queue_drained(super::queue_site::DUE);
                    textures.collect_due_and_census_mode(frame, due, skip, prioritized)
                };
                let (order, known) = due.ordered_reusing(max, prioritized);
                (order, known, census)
            });
        }
        let hints = self.due_hints.each_ref().map(|h| h.load(Ordering::Relaxed));
        let mut due = Due::with_capacity(hints, prioritized);
        let census = if snapshot {
            thread_local! {
                static ENTRIES: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
                static WANTED: std::cell::RefCell<Vec<(DueBucket, u32, u32, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            ENTRIES.with_borrow_mut(|entries| {
                WANTED.with_borrow_mut(|wanted| {
                    wanted.clear();
                    let base = if skip {
                        match self.queue_read(super::queue_site::DUE).copy_active_entries(frame, entries) {
                            Err(c) => return c,
                            Ok(base) => Some(base),
                        }
                    } else {
                        self.queue_read(super::queue_site::DUE).copy_entries(entries);
                        None
                    };
                    let (census, _) = scan_due_with(entries, frame, &mut due, prioritized, base, |_| None, Some(wanted));
                    if !wanted.is_empty() {
                        let textures = self.queue_read(super::queue_site::DUE);
                        fill_checked_with(&mut due, wanted, |index, write| textures.checked_if_same(index, write));
                    }
                    census
                })
            })
        } else {
            let textures = self.queue(super::queue_site::DUE);
            textures.collect_due_and_census_mode(frame, &mut due, skip, prioritized)
        };
        let next_hint = |n: usize| if n == 0 { 0 } else { n.saturating_add((n >> 3).max(16)) };
        self.due_hints[0].store(next_hint(due.again.len()), Ordering::Relaxed);
        self.due_hints[1].store(next_hint(due.fresh.len()), Ordering::Relaxed);
        self.due_hints[2].store(next_hint(due.checked.len()), Ordering::Relaxed);
        if prioritized {
            self.due_hints[3].store(next_hint(due.urgent.len()), Ordering::Relaxed);
            self.due_hints[4].store(next_hint(due.tabled.len()), Ordering::Relaxed);
            self.due_hints[5].store(next_hint(due.away.len()), Ordering::Relaxed);
        }
        let (order, known) = due.ordered_with(max, prioritized);
        (order, known, census)
    }

    /// The write of the entry the queue holds for title slot `index`, by its
    /// marks (0: none; [`QueueMarks`]); `None`: not known so (ask the queue).
    pub(crate) fn texture_slot_write(&self, index: u32) -> Option<u64> {
        if !queue_marks() {
            return None;
        }
        if self.ingress.is_some() {
            return self.marks.fast_write(index);
        }
        self.marks.get(index)
    }

    /// What the pass found of slots it took, each with the write it was
    /// handed and the frame it was found in, told under one take of the
    /// lock, as [`HostHeap::texture_slot_done`], `_recheck`, `_later` and
    /// `_held` tell it one at a time. Leaves `told` empty.
    pub(crate) fn texture_slots_told(&self, told: &mut Vec<(u32, u64, u64, Told)>) {
        if told.is_empty() {
            return;
        }
        let has_ingress = self.ingress.is_some();
        let mut textures = self.queue_drained(super::queue_site::TELL);
        for (index, write, frame, what) in told.drain(..) {
            match what {
                Told::Done(again) => {
                    textures.note_served(index, write, frame);
                    match again {
                        Some((due, mapped)) => textures.partly(index, write, due, mapped),
                        None if has_ingress => {
                            let _ = textures.take_out_keep_newer(index, write);
                        }
                        None => textures.done(index, write),
                    }
                }
                Told::Recheck(due, at, print, looks, uploaded) => {
                    textures.note_served(index, write, frame);
                    textures.recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(at, most) => textures.later(index, write, at, most),
                Told::ParkAway(at, most, immediate) => textures.park_away_or_later(index, write, at, most, immediate),
                Told::Held(due) => textures.hold(index, write, due),
            }
        }
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = if let Some(ingress) = &self.ingress {
            ingress.latest_seq()
        } else if queue_marks() {
            self.marks.writes()
        } else if queue_snapshot_active() {
            self.queue_read(super::queue_site::OTHER).writes
        } else {
            self.queue(super::queue_site::OTHER).writes
        };
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        let remapped = if remap_every_heap() {
            // This heap's cursor, then the history, in that order as in
            // `refresh_remapped`: a range another heap took is news here.
            let cursor = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
            REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).latest != *cursor
        } else {
            noted(&REMAPPED)
        };
        let page_written = if crate::heap_marks::indirect_heap_fast() {
            PAGE_WRITTEN_PENDING.load(Ordering::Acquire) && noted(&PAGE_WRITTEN)
        } else {
            noted(&PAGE_WRITTEN)
        };
        (writes, remapped || page_written || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let mut out = if self.desc_fast {
            self.queue_drained(super::queue_site::OTHER).all_due(frame)
        } else if queue_snapshot_active() {
            if queue_marks() && self.marks.len() == 0 {
                return Vec::new();
            }
            self.queue_read(super::queue_site::OTHER).all_due(frame)
        } else {
            self.queue(super::queue_site::OTHER).all_due(frame)
        };
        out.sort_unstable_by_key(|&(index, _)| index);
        out
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let has_ingress = self.ingress.is_some();
        let mut textures = self.queue_drained(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None if has_ingress => {
                let _ = textures.take_out_keep_newer(index, write);
            }
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.queue_drained(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.texture_slot_checked_with(index, queue_snapshot_active())
    }

    fn texture_slot_checked_with(&self, index: u32, snapshot: bool) -> Option<(u64, u64, u64, u8, u64)> {
        if self.desc_fast {
            if queue_marks() && self.marks.checked_count() == 0 {
                return None;
            }
            return self.queue_drained(super::queue_site::TELL).checked(index);
        }
        if snapshot {
            if queue_marks() && self.marks.checked_count() == 0 {
                return None;
            }
            self.queue_read(super::queue_site::TELL).checked(index)
        } else {
            self.queue(super::queue_site::TELL).checked(index)
        }
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.queue_drained(super::queue_site::TELL);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::park_away_or_later`].
    pub(crate) fn texture_slot_park_away(&self, index: u32, write: u64, frame: u64, most: u64, immediate: bool) {
        let mut textures = self.queue_drained(super::queue_site::TELL);
        textures.park_away_or_later(index, write, frame, most, immediate);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.queue_drained(super::queue_site::TELL).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        if queue_marks() && !self.marks.has_held() {
            return 0;
        }
        self.queue_drained(super::queue_site::MADE_DUE).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.texture_slot_mapped_with(index, queue_snapshot_active())
    }

    fn texture_slot_mapped_with(&self, index: u32, snapshot: bool) -> u64 {
        if self.desc_fast {
            if queue_marks() && self.marks.mapped_count() == 0 {
                return 0;
            }
            return self.queue_drained(super::queue_site::TELL).mapped(index);
        }
        if snapshot {
            if queue_marks() && self.marks.mapped_count() == 0 {
                return 0;
            }
            self.queue_read(super::queue_site::TELL).mapped(index)
        } else {
            self.queue(super::queue_site::TELL).mapped(index)
        }
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap). With
    /// `VICTORY_REMAP_EVERY_HEAP=1` each heap takes those since its own
    /// last pass ([`HostHeap::refresh_remapped`]).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        if remap_every_heap() {
            return self.refresh_remapped(&REMAP_HISTORY, frame);
        }
        let skip = tex_skip() || self.desc_fast;
        let mut woken_overflow = 0usize;
        if skip {
            let dropped = STALE[2].load(Relaxed);
            if dropped != self.last_remap_dropped.load(Relaxed)
                && self.last_remap_dropped.swap(dropped, Relaxed) != dropped
            {
                woken_overflow = self.queue_drained(super::queue_site::MADE_DUE).wake_all_away(frame);
            }
        }
        if self.desc_fast {
            thread_local! {
                static SCRATCH: std::cell::RefCell<(Vec<(u64, u64)>, Vec<u32>, Vec<bool>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            return SCRATCH.with_borrow_mut(|(ranges, slots, soon)| {
                ranges.clear();
                {
                    let mut guard = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_empty() {
                        return woken_overflow;
                    }
                    std::mem::swap(&mut *guard, ranges);
                }
                join(ranges);
                slots.clear();
                {
                    let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                    for &(start, end) in ranges.iter() {
                        placed.slots_in_into(start, end, slots);
                    }
                }
                if ranges.capacity() > 4096 {
                    ranges.clear();
                    ranges.shrink_to(4096);
                }
                slots.sort_unstable();
                slots.dedup();
                slots.retain(|&slot| !self.tabled_lately(slot, frame) || self.queued(slot) != Some(false));
                if slots.is_empty() {
                    return woken_overflow;
                }
                soon.clear();
                if gone_neutral_on() {
                    let mut gone = self.gone_slots.lock().unwrap_or_else(|e| e.into_inner());
                    let has_gone = !gone.is_empty();
                    soon.extend(slots.iter().map(|slot| has_gone && gone.remove(slot)));
                }
                let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
                let mut woke = 0usize;
                for (i, &slot) in slots.iter().enumerate() {
                    if self.tabled_lately(slot, frame) && !textures.is_dormant(slot) {
                        continue;
                    }
                    let is_soon = soon.get(i).copied().unwrap_or(false);
                    if let Some(ingress) = &self.ingress {
                        let seq = ingress.alloc_seq();
                        if is_soon {
                            textures.changed_soon_with_seq(slot, frame, frame + 1, seq);
                            GONE_NEUTRAL[1].fetch_add(1, Relaxed);
                        } else {
                            textures.changed_with_seq(slot, frame, frame + 1, seq);
                        }
                    } else if is_soon {
                        textures.changed_soon(slot, frame, frame + 1);
                        GONE_NEUTRAL[1].fetch_add(1, Relaxed);
                    } else {
                        textures.changed(slot, frame, frame + 1);
                    }
                    woke += 1;
                }
                if slots.capacity() > 4096 {
                    slots.clear();
                    slots.shrink_to(4096);
                }
                if soon.capacity() > 4096 {
                    soon.clear();
                    soon.shrink_to(4096);
                }
                STALE[3].fetch_add(woke as u64, Relaxed);
                woke + woken_overflow
            });
        }
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return woken_overflow;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = if crate::heap_marks::indirect_heap_fast() {
            let mut out = Vec::new();
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.slots_in_many(&ranges, &mut out);
            out
        } else {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame) || (skip && self.queued(slot) != Some(false)));
        if slots.is_empty() {
            return woken_overflow;
        }
        // With `VICTORY_GONE_NEUTRAL=1`, which of them were given up as
        // streamed out: taken out of the set under its lock alone, let go
        // before the queue's (upstream took the queue's under it).
        let soon: Vec<bool> = if gone_neutral_on() {
            let mut gone = self.gone_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|slot| !gone.is_empty() && gone.remove(slot)).collect()
        } else {
            Vec::new()
        };
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        let mut woke = 0usize;
        for (i, &slot) in slots.iter().enumerate() {
            if skip && self.tabled_lately(slot, frame) && !textures.is_dormant(slot) {
                continue;
            }
            if soon.get(i).copied().unwrap_or(false) {
                textures.changed_soon(slot, frame, frame + 1);
                GONE_NEUTRAL[1].fetch_add(1, Relaxed);
            } else {
                textures.changed(slot, frame, frame + 1);
            }
            woke += 1;
        }
        STALE[3].fetch_add(woke as u64, Relaxed);
        woke + woken_overflow
    }

    /// [`HostHeap::texture_slots_remapped`] with `VICTORY_REMAP_EVERY_HEAP=1`:
    /// takes the ranges of `history` after this heap's cursor (all its
    /// placed slots when some of them were dropped) and makes the slots
    /// there due from the next frame, as the stable pass does with the
    /// ranges it takes. Locks this heap's cursor, then the history (let go
    /// before anything else), then `placed`, then the queue, each let go
    /// before the next but the cursor, held to the end. It only marks
    /// slots due: views are made by the pass, where they always are.
    fn refresh_remapped(&self, history: &Mutex<RemapQueue>, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let mut cursor = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let (latest, mut ranges) = {
            let mut history = history.lock().unwrap_or_else(|e| e.into_inner());
            if history.latest == *cursor {
                return 0;
            }
            (history.latest, history.snapshot(*cursor))
        };
        let dropped = ranges.is_none();
        // Taken ranges can still touch or overlap: one lookup each.
        if let Some(ranges) = ranges.as_mut() {
            join(ranges);
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            match ranges {
                Some(ranges) if crate::heap_marks::indirect_heap_fast() => {
                    let mut out = Vec::new();
                    placed.slots_in_many(&ranges, &mut out);
                    out
                }
                Some(ranges) => ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect(),
                None => placed.by_slot.keys().copied().collect(),
            }
        };
        slots.sort_unstable();
        slots.dedup();
        let skip = tex_skip() || self.desc_fast;
        slots.retain(|&slot| !self.tabled_lately(slot, frame) || (skip && self.queued(slot) != Some(false)));
        // Moved on although no slot matched (2fe2d4cc): else a later drop
        // of these ranges would make the heap look at all its slots.
        *cursor = latest;
        if slots.is_empty() {
            if skip && dropped {
                return self.queue_drained(super::queue_site::MADE_DUE).wake_all_away(frame);
            }
            return 0;
        }
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        let woken_overflow = if skip && dropped { textures.wake_all_away(frame) } else { 0 };
        let mut woke = 0usize;
        for &slot in &slots {
            if skip && self.tabled_lately(slot, frame) && !textures.is_dormant(slot) {
                continue;
            }
            if let Some(ingress) = &self.ingress {
                textures.changed_with_seq(slot, frame, frame + 1, ingress.alloc_seq());
            } else {
                textures.changed(slot, frame, frame + 1);
            }
            woke += 1;
        }
        STALE[3].fetch_add(woke as u64, Relaxed);
        woke + woken_overflow
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) or skipped on an incomplete refresh ([`read_incomplete`])
    /// due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let has_incomplete = INCOMPLETE_PENDING.load(Ordering::Acquire);
        if crate::heap_marks::indirect_heap_fast()
            && !SHORT_PENDING.load(Ordering::Acquire)
            && !has_incomplete
        {
            return 0;
        }
        let mut starts = {
            let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
            SHORT_PENDING.store(false, Ordering::Release);
            std::mem::take(&mut short.0)
        };
        if has_incomplete {
            let mut guard = INCOMPLETE.lock().unwrap_or_else(|e| e.into_inner());
            INCOMPLETE_PENDING.store(false, Ordering::Release);
            starts.extend(std::mem::take(&mut guard.0));
        }
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        for &slot in &slots {
            if let Some(ingress) = &self.ingress {
                textures.changed_with_seq(slot, frame, frame + 1, ingress.alloc_seq());
            } else {
                textures.changed(slot, frame, frame + 1);
            }
        }
        slots.len()
    }

    /// Re-queues descriptor slots whose copy-queue ahead upload aborted
    /// (`VICTORY_VRAM_TIGHT=1` copy error or incomplete refresh) so they retry
    /// immediately instead of staying stuck on `neutral()` forever.
    pub(crate) fn texture_slots_aborted_ahead(&self, frame: u64) -> usize {
        if self.sampler || ABORTED_AHEAD_COUNT.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let own = std::ptr::from_ref(self) as usize;
        let mine: Vec<(u32, u64, u64)> = {
            let mut aborted = ABORTED_AHEAD.lock().unwrap_or_else(|e| e.into_inner());
            if aborted.is_empty() {
                ABORTED_AHEAD_COUNT.store(0, Ordering::Release);
                return 0;
            }
            let (mine, rest): (Vec<_>, Vec<_>) = aborted.drain(..).partition(|&(heap, ..)| heap == own);
            *aborted = rest;
            ABORTED_AHEAD_COUNT.store(aborted.len(), Ordering::Release);
            mine.into_iter().map(|(_, index, handle, key)| (index, handle, key)).collect()
        };
        if mine.is_empty() {
            return 0;
        }
        let mut requeue = Vec::with_capacity(mine.len());
        for (index, handle, key) in mine {
            if index >= self.count || key == 0 || record_key(handle) != key {
                continue;
            }
            if self.made.get(index) == Some(key) {
                continue;
            }
            requeue.push(index);
        }
        if requeue.is_empty() {
            return 0;
        }
        requeue.sort_unstable();
        requeue.dedup();
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &index in &requeue {
            textures.changed_soon(index, frame, frame);
        }
        requeue.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ihf = crate::heap_marks::indirect_heap_fast();
        if ihf && !PAGE_WRITTEN_PENDING.load(Ordering::Acquire) {
            return 0;
        }
        let mut ranges = {
            let mut guard = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            PAGE_WRITTEN_PENDING.store(false, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        if ranges.is_empty() {
            return 0;
        }
        if ihf && !self.desc_fast {
            join(&mut ranges);
        }
        let due = crate::watch::page_writes() & 2 != 0;
        if self.desc_fast {
            if !due {
                // When bit 2 is off (default), `slots_written_under` would lock
                // `self.placed` and `self.textures` only to return 0 made due;
                // retain ranges directly for decoration/ped bakes.
                let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
                kept.extend(ranges);
                if kept.len() > 256 {
                    join(&mut kept);
                    const MOST: usize = 1 << 14;
                    if kept.len() > MOST {
                        let drop_n = kept.len() - MOST;
                        kept.drain(..drop_n);
                    }
                }
                return 0;
            }
            join(&mut ranges);
        }
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = Vec::new();
        {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if crate::heap_marks::indirect_heap_fast() {
                placed.slots_holding_many(&ranges, &mut slots);
            } else {
                for &(start, end) in &ranges {
                    placed.slots_holding_into(start, end, &mut slots);
                }
            }
        }
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        slots.retain(|&slot| textures.was_uploaded(slot));
        for &slot in &slots {
            if let Some(ingress) = &self.ingress {
                textures.changed_with_seq(slot, frame, frame, ingress.alloc_seq());
            } else {
                textures.changed(slot, frame, frame);
            }
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = Vec::new();
        {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if crate::heap_marks::indirect_heap_fast() {
                placed.slots_holding_many(ranges, &mut slots);
            } else {
                for &(start, end) in ranges {
                    placed.slots_holding_into(start, end, &mut slots);
                }
            }
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        if held == 0 {
            return [0, 0, 0];
        }
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|&slot| textures.was_uploaded(slot));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            if let Some(ingress) = &self.ingress {
                textures.changed_with_seq(slot, frame, frame + PAGE_WRITE_AFTER, ingress.alloc_seq());
            } else {
                textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
            }
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        if let Some(kept_bits) = &self.kept_bits
            && self.quick.get(index as usize).is_some_and(|q| q.load(Ordering::Acquire) == key)
        {
            let has = kept_bits.contains(index);
            if self.made.get(index) == Some(key) {
                return has;
            }
        }
        let _made = self.made.lock(index);
        if tex_pub_batch() {
            self.made.get(index) == Some(key) && self.has_kept(index)
        } else {
            self.made.get(index) == Some(key) && self.kept_in(index).is_some()
        }
    }

    /// Strictly lock-free variant of [`HostHeap::texture_slot_made_from`] for
    /// read-only worker prechecks (`VICTORY_DESC_SLOT_FAST=1`): returns
    /// `Some(false)` when `key == 0 || made != key`, `Some(has_kept)` when
    /// `quick == key && made == key`, or `None` if a lock would be needed.
    pub(crate) fn texture_slot_made_from_lockfree(&self, index: u32, handle: u64) -> Option<bool> {
        if index >= self.count {
            return Some(false);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG || key == 0 || self.made.get(index) != Some(key) {
            return Some(false);
        }
        let kept_bits = self.kept_bits.as_ref()?;
        if self.quick.get(index as usize).is_some_and(|q| q.load(Ordering::Acquire) == key) {
            let has = kept_bits.contains(index);
            if self.made.get(index) == Some(key) {
                return Some(has);
            }
        }
        None
    }

    /// Lock-free check whether title slot `index` is tracked in `self.spanned`.
    #[inline]
    pub(crate) fn is_spanned(&self, index: u32) -> bool {
        self.spanned.contains(index)
    }

    /// Lock-free check whether title slot `index` is tracked in `self.buffers`.
    #[inline]
    pub(crate) fn is_buffered(&self, index: u32) -> bool {
        self.buffers.contains(index)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.queue_drained(super::queue_site::MADE_DUE);
        for &slot in &slots {
            if let Some(ingress) = &self.ingress {
                textures.changed_with_seq(slot, frame, frame + 1, ingress.alloc_seq());
            } else {
                textures.changed(slot, frame, frame + 1);
            }
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let finished = crate::host::submissions().1;
        let starts = {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
            if after.is_empty() && now.is_empty() {
                return 0;
            }
            take_ready_reshown_from(&mut after, &mut now, finished)
        };
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        if tex_pub_batch()
            && staged(false, 0).is_some()
            && let Some(remade) = self.texture_views_remade_batched(slots.clone(), finished)
        {
            return remade;
        }
        let remake_one = |slot: u32| -> usize {
            let mut refs = ViewRefs::default();
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                return 0;
            };
            if self.has_pending_clear(slot) {
                return 0;
            }
            let Some(view) = refs.at(key as u32, (key >> 32) as u32) else {
                return 0;
            };
            if let Some(kept) = make_ready_for_publish(&view, self.at(slot), finished) {
                self.cancel_deferred_clear(slot);
                self.put(slot, made_entries()[0]);
                self.keep(slot, kept);
                if self.desc_fast {
                    self.quick_is(slot, key);
                }
                1
            } else {
                0
            }
        };
        if crate::texture::par::mt_on() && slots.len() >= crate::texture::par::MIN_SLOTS {
            let (unique, dups) = crate::texture::par::partition_distinct_slots(slots, |&s| s);
            let mut remade = 0usize;
            if unique.len() >= 2 {
                let threads = crate::texture::par::threads();
                let next = std::sync::atomic::AtomicUsize::new(0);
                let done = std::sync::atomic::AtomicUsize::new(0);
                let workers = threads.min(unique.len()).max(1);
                crate::land::each_texpar(threads, workers, &|_| {
                    let _in_pass = crate::texture::par::enter_worker_in_pass();
                    let mut local = 0usize;
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= unique.len() {
                            break;
                        }
                        local += remake_one(unique[i]);
                    }
                    if local != 0 {
                        done.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                remade += done.load(std::sync::atomic::Ordering::Relaxed);
            } else {
                for slot in unique {
                    remade += remake_one(slot);
                }
            }
            for slot in dups {
                remade += remake_one(slot);
            }
            return remade;
        }
        let mut remade = 0;
        for slot in slots {
            remade += remake_one(slot);
        }
        remade
    }

    /// Two-phase batched remake for `VICTORY_TEX_PUB_BATCH=1`: resolves/caches
    /// SRVs off-lock in chunks of 128, then acquires sorted ascending `Made`
    /// stripe locks and commits all descriptors in one `CopyDescriptors` call
    /// and one `retire_resources` call.
    fn texture_views_remade_batched(&self, mut slots: Vec<u32>, finished: u64) -> Option<usize> {
        let host = host()?;
        if slots.is_empty() {
            return Some(0);
        }
        slots.sort_unstable();
        slots.dedup();
        let mut remade = 0usize;
        let mut dsts = Vec::with_capacity(128);
        let mut srcs = Vec::with_capacity(128);
        let mut stripes = Vec::with_capacity(128);
        let mut retired = Vec::new();
        let track_alias = !self.sampler && crate::resource::alias_cast_on();
        for chunk in slots.chunks(128) {
            let alias_gen_before = if track_alias { crate::resource::alias_cast_gen() } else { 0 };
            let mut alias_slots = Vec::new();
            let mut refs = ViewRefs::default();
            let mut prepared: Vec<(u32, u64, D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>, [u32; 2])> =
                Vec::with_capacity(chunk.len());
            with_srv_cache(|cache| {
                cache.begin_batch();
                for &slot in chunk {
                    let Some(key) = self.made.get(slot).filter(|&k| k != 0) else {
                        continue;
                    };
                    if self.has_pending_clear(slot) {
                        continue;
                    }
                    let Some(view) = refs.at(key as u32, (key >> 32) as u32) else {
                        continue;
                    };
                    let resolved = match placed_texture_ready(&view, finished) {
                        Ok(resolved) => resolved,
                        Err(()) => continue,
                    };
                    let stage_view = resolved.as_ref().unwrap_or(&view);
                    if track_alias {
                        LAST_MADE_R9G9B9E5_PLACED.set(false);
                    }
                    if let Some((src, kept, entry)) = cache.stage_make(stage_view) {
                        if track_alias && LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                            alias_slots.push(slot);
                        }
                        prepared.push((slot, key, src, kept, entry));
                    }
                }
            })?;
            if prepared.is_empty() {
                continue;
            }
            prepared.sort_unstable_by_key(|&(slot, ..)| (slot as usize % Made::LOCKS, slot));
            stripes.clear();
            for &(slot, ..) in &prepared {
                stripes.push(slot as usize % Made::LOCKS);
            }
            stripes.dedup();
            dsts.clear();
            srcs.clear();
            retired.clear();
            {
                let _guards: Vec<_> = stripes.iter().map(|&s| self.made.lock_stripe(s)).collect();
                let mut valid = Vec::with_capacity(prepared.len());
                for (slot, key, src, kept, entry) in prepared {
                    if self.made.get(slot) != Some(key) || self.has_pending_clear(slot) {
                        continue;
                    }
                    if let Some(table) = &self.mark_views {
                        table.write(slot, entry);
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(written) = self.written.get(slot as usize) {
                        written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
                    }
                    dsts.push(self.cpu(slot));
                    srcs.push(src);
                    valid.push((slot, key, kept));
                }
                copy_descriptors_batch(&host.device, &dsts, &srcs, self.step as usize);
                for (slot, key, kept) in valid {
                    self.cancel_deferred_clear(slot);
                    self.set_template(slot, TID_NONE);
                    self.swap_kept_into(slot, kept, &mut retired);
                    self.quick_is(slot, key);
                    remade += 1;
                }
            }
            for slot in alias_slots {
                self.record_alias_cast_slot(slot, alias_gen_before);
            }
            if !retired.is_empty() {
                crate::host::retire_resources(std::mem::take(&mut retired));
            }
        }
        Some(remade)
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        self.texture_slot_gone_state(index) == AwayState::Unmade
    }

    /// Like [`HostHeap::texture_slot_gone`], distinguishing an unmade/idle slot
    /// ([`AwayState::Idle`]), a made slot waiting on `AWAY_MS`
    /// ([`AwayState::Counting`]), and one just unmade ([`AwayState::Unmade`]).
    pub(crate) fn texture_slot_gone_state(&self, index: u32) -> AwayState {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        if (crate::heap_marks::indirect_heap_fast() || self.desc_fast)
            && self.made.get(index).is_none_or(|key| key == 0)
        {
            return AwayState::Idle;
        }
        let mut refs = ViewRefs::default();
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return AwayState::Idle;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return AwayState::Counting,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                    self.away_len.store(away.len(), Ordering::Release);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    self.away_len.store(away.len(), Ordering::Release);
                    return AwayState::Counting;
                }
            }
        }
        let gone_start = if crate::shadow::stream_bound() && crate::shadow::vehicle_stream_safe() {
            self.placed.lock().unwrap_or_else(|e| e.into_inner()).by_slot.get(&index).copied()
        } else {
            None
        };
        self.unmake(index, &mut refs);
        if let Some(start) = gone_start {
            crate::texture::live_remove_unmapped(start as usize);
        }
        if gone_neutral_on() {
            // (Under the slot's lock, as `away` above; a leaf lock.)
            self.gone_slots.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
            GONE_NEUTRAL[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        AwayState::Unmade
    }

    /// Whether slot `index` is tracked in `self.placed` (`Spans`) with no other
    /// span starting inside its held byte range `[start, held)`. When true,
    /// `Spans::slots_in` is guaranteed to return `index` for any page mapped
    /// anywhere in `[start, held)`.
    pub(crate) fn texture_slot_in_spans_exclusively(&self, index: u32) -> bool {
        let bit = 1u64 << (index % 64);
        if self.spanned.0.get(index as usize / 64).is_some_and(|w| w.load(Ordering::Acquire) & bit == 0) {
            return false;
        }
        let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&start) = placed.by_slot.get(&index) else {
            return false;
        };
        let Some(&(end, _)) = placed.by_start.get(&start) else {
            return false;
        };
        let held = placed.first.get(&index).map_or(end, |&(_, h)| h.min(end));
        placed.next_start(start, held).is_none()
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// When a texture upload is refused for lack of VRAM (`reserve_refuses` or
    /// `!room`), releases a stale host texture held in `index` from a *different*
    /// earlier texture (`!same_placed_texture`), breaking the circular deadlock
    /// where `keep_shown` pins evicted-cutscene VRAM (`references > 1`) while
    /// new-cutscene textures are refused. Same-texture mip upgrades (`Kin::Same`,
    /// e.g. character clothing sharpening from mip 2 to mip 0) keep showing
    /// their existing low-res copy so clothes do not flash neutral/black.
    pub(crate) fn texture_slot_release_other_on_full(&self, index: u32, handle: u64) -> bool {
        if self.sampler {
            return false;
        }
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if shown == 0 || key == 0 || shown == key {
            return false;
        }
        let mut old_refs = ViewRefs::default();
        let mut new_refs = ViewRefs::default();
        let _made = self.made.lock(index);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if shown == 0 || shown == key || record_key(handle) != key {
            return false;
        }
        let Some(old) = old_refs.at(shown as u32, (shown >> 32) as u32) else {
            self.unmake(index, &mut old_refs);
            return true;
        };
        if !is_texture_view(&old) {
            return false;
        }
        if let Some(new) = new_refs.at(key as u32, (key >> 32) as u32)
            && (same_placed_texture(&old, &new)
                || matches!((&old, &new), (View::Shader(a, _), View::Shader(b, _)) if a == b))
        {
            return false;
        }
        self.unmake(index, &mut old_refs);
        true
    }

    /// Reads the upload source and, when enabled, pins its record for publication.
    pub(crate) fn deferred_texture_source(&self, index: u32, handle: u64) -> Option<(HeldView, Option<u64>)> {
        if crate::asked_for!("VICTORY_UPLOAD_IDENTITY") {
            self.prepare_bake_slot(index, handle).map(|(view, key)| (view, Some(key)))
        } else {
            super::view_held(handle).map(|view| (view, None))
        }
    }

    /// Slot `index` is made from the uploaded record
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64, uploaded: Option<u64>) {
        self.flip(list, index, handle, uploaded, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64, uploaded: Option<u64>) {
        if self.show_later(index, handle, uploaded) {
            self.flip(list, index, handle, uploaded, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64, uploaded: Option<u64>) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = uploaded.unwrap_or_else(|| record_key(handle));
        let view = view_held_at(key as u32, (key >> 32) as u32);
        let (true, Some((view, _refs))) = (key != 0, view) else {
            return false;
        };
        let mut old_refs = ViewRefs::default();
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key || (uploaded.is_some() && record_key(handle) != key) {
                return false;
            }
            self.cancel_deferred_clear(index);
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = old_refs.at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| kept_meanwhile(&old, &view));
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                if tex_pub_batch()
                    && !self.sampler
                    && staged(false, 0).is_some()
                    && let Some(tpl) = templates()
                {
                    let tid = neutral_template_id(&view);
                    let has_tex = template_kept(tid, tpl.has_neutral).is_some();
                    if shown == 0 && self.template_of(index) == tid {
                        TEX_PUB_STATS[2].fetch_add(1, Relaxed);
                        LATE[3].fetch_add(u64::from(has_tex), Relaxed);
                    } else {
                        self.quick_is(index, 0);
                        self.made.set(index, 0);
                        self.write_template_direct(index, tid, tpl);
                        LATE[3].fetch_add(u64::from(has_tex), Relaxed);
                    }
                } else {
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    self.set_template(index, TID_NONE);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
                    self.clear_twin(index);
                    LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                    self.keep(index, kept);
                }
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64, uploaded: Option<u64>) {
        if let Some(flip) = self.ahead_flip(index, handle, uploaded) {
            register_ahead_flip(job, flip);
        }
    }

    /// Runs the per-slot neutral-descriptor preparation (`show_later`) so
    /// `VICTORY_TEXPAR_MT` workers can prepare disjoint slots in parallel
    /// before ordered `HostList` / copy-queue flip registration.
    pub(crate) fn prepare_show_later(&self, index: u32, handle: u64, uploaded: Option<u64>) -> bool {
        self.show_later(index, handle, uploaded)
    }

    /// Registers a `show_after` list flip after [`HostHeap::prepare_show_later`]
    /// already succeeded for `index`.
    pub(crate) fn texture_slot_flip_after_later(&self, list: &crate::host::HostList, index: u32, handle: u64, uploaded: Option<u64>) {
        self.flip(list, index, handle, uploaded, Some(crate::frame::current()));
    }

    /// Registers an `ahead` completion flip after [`HostHeap::prepare_show_later`]
    /// already succeeded for `index`.
    pub(crate) fn texture_slot_show_ahead_after_later(
        &self,
        job: &crate::texture::ahead::Job,
        index: u32,
        handle: u64,
        uploaded: Option<u64>,
    ) {
        let heap = std::ptr::from_ref(self) as usize;
        let key = Self::flip_key(handle, uploaded);
        let flip = Flip { after: 0, heap, index, handle, key, late: Some(crate::frame::current()) };
        register_ahead_flip(job, flip);
    }

    /// [`HostHeap::texture_slot_flip`] of a texture whose upload `job` makes
    /// (`VICTORY_UPLOAD_AHEAD_MORE=1`): the slot keeps showing its earlier
    /// view until the copy has run, with no neutral flash.
    pub(crate) fn texture_slot_flip_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64, uploaded: Option<u64>) {
        let flip = self.ahead_flip_keep(index, handle, uploaded);
        register_ahead_flip(job, flip);
    }

    fn ahead_flip(&self, index: u32, handle: u64, uploaded: Option<u64>) -> Option<Flip> {
        if !self.show_later(index, handle, uploaded) {
            return None;
        }
        let heap = std::ptr::from_ref(self) as usize;
        let key = Self::flip_key(handle, uploaded);
        Some(Flip { after: 0, heap, index, handle, key, late: Some(crate::frame::current()) })
    }

    fn ahead_flip_keep(&self, index: u32, handle: u64, uploaded: Option<u64>) -> Flip {
        let heap = std::ptr::from_ref(self) as usize;
        let key = Self::flip_key(handle, uploaded);
        Flip { after: 0, heap, index, handle, key, late: None }
    }

    fn flip_key(handle: u64, uploaded: Option<u64>) -> u64 {
        if let Some(key) = uploaded {
            PINNED_UPLOADS.fetch_add(1, Ordering::Relaxed);
            key
        } else {
            record_key(handle)
        }
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(((view, _refs), uploaded)) = self.deferred_texture_source(index, handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle, uploaded);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, uploaded: Option<u64>, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (heap, key) = (std::ptr::from_ref(self) as usize, Self::flip_key(handle, uploaded));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        if PENDING_BATCH_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let batches = PENDING_LIST_FLIP_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
            if batches.values().any(|b| b.heap == own && !b.flips.is_empty()) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        let own = std::ptr::from_ref(self) as usize;
        let mut mine = if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            Vec::new()
        } else {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
                pending.drain(..).partition(|p| p.flip.heap == own);
            *pending = rest;
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
            mine
        };
        if PENDING_BATCH_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let mut batches = PENDING_LIST_FLIP_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
            let ids: Vec<u64> = batches
                .iter()
                .filter_map(|(&id, b)| (b.heap == own).then_some(id))
                .collect();
            for id in ids {
                if let Some(batch) = batches.remove(&id) {
                    for flip in batch.flips {
                        mine.push(PendingListFlip { id, origin: batch.origin, flip });
                    }
                }
            }
            PENDING_BATCH_COUNT.store(batches.len(), std::sync::atomic::Ordering::Release);
        }
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        if item.id & PENDING_BATCH_FLAG != 0 {
            let mut batches = PENDING_LIST_FLIP_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
            let entry = batches.entry(item.id).or_insert_with(|| PendingFlipBatch {
                origin: item.origin,
                heap: item.flip.heap,
                flips: Vec::new(),
            });
            entry.flips.push(item.flip);
            PENDING_BATCH_COUNT.store(batches.len(), std::sync::atomic::Ordering::Release);
            return;
        }
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(HeldView, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_held_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let mut refs = ViewRefs::default();
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = refs.at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.cancel_deferred_clear(index);
                self.put(index, made_entries()[0]);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.set_template(index, TID_NONE);
                self.made.set(index, key);
                self.keep(index, kept);
                if tex_pub_batch() || self.desc_fast {
                    self.quick_is(index, key);
                }
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Batched version of [`HostHeap::publish_uploaded_slot`] for
    /// `VICTORY_TEX_PUB_BATCH=1`.
    pub(crate) fn publish_uploaded_slots_batch(&self, items: &[(u32, u64, u64)]) -> usize {
        if !tex_pub_batch() || self.sampler || staged(false, 0).is_none() || items.len() <= 1 {
            return items
                .iter()
                .filter(|&&(index, handle, key)| self.publish_uploaded_slot(index, handle, key))
                .count();
        }
        let Some(host) = host() else { return 0 };
        let tpl_null_buf = templates().map(|t| t.handle(TID_NULL_BUF));
        let mut published = 0usize;
        let mut dsts = Vec::with_capacity(128);
        let mut srcs = Vec::with_capacity(128);
        let mut stripes = Vec::with_capacity(128);
        let mut retired = Vec::new();
        let track_alias = !self.sampler && crate::resource::alias_cast_on();
        for chunk in items.chunks(128) {
            let alias_gen_before = if track_alias { crate::resource::alias_cast_gen() } else { 0 };
            let mut alias_slots = Vec::new();
            let mut refs = ViewRefs::default();
            let mut prepared = Vec::with_capacity(chunk.len());
            let mut seen_slots = std::collections::HashSet::with_capacity(chunk.len());
            let ran = with_srv_cache(|cache| {
                cache.begin_batch();
                for &(index, handle, key) in chunk {
                    if index >= self.count || key == 0 || !seen_slots.insert(index) {
                        continue;
                    }
                    if self.made.get(index) == Some(key) || record_key(handle) != key {
                        continue;
                    }
                    let Some(view) = refs.at(key as u32, (key >> 32) as u32) else {
                        continue;
                    };
                    if track_alias {
                        LAST_MADE_R9G9B9E5_PLACED.set(false);
                    }
                    if let Some((src, kept, entry)) = cache.stage_make(&view) {
                        if track_alias && LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                            alias_slots.push(index);
                        }
                        prepared.push((index, handle, key, view, src, kept, entry));
                    }
                }
            });
            if ran.is_none() {
                for &(index, handle, key) in chunk {
                    if self.publish_uploaded_slot(index, handle, key) {
                        published += 1;
                    }
                }
                continue;
            }
            if prepared.is_empty() {
                continue;
            }
            // Note spans/buffers under single slot locks first (same lock order as publish_uploaded_slot).
            let mut all_stale = Vec::new();
            let mut ready = Vec::with_capacity(prepared.len());
            for (index, handle, key, view, src, kept, entry) in prepared {
                let stale = {
                    let _made = self.made.lock(index);
                    if self.made.get(index) == Some(key) || record_key(handle) != key {
                        continue;
                    }
                    self.note_buffer(index, Some(&view), true)
                };
                if !stale.is_empty() {
                    all_stale.push((index, stale));
                }
                ready.push((index, handle, key, src, kept, entry));
            }
            if !ready.is_empty() {
                ready.sort_unstable_by_key(|&(index, ..)| (index as usize % Made::LOCKS, index));
                stripes.clear();
                for &(index, ..) in &ready {
                    stripes.push(index as usize % Made::LOCKS);
                }
                stripes.dedup();
                dsts.clear();
                srcs.clear();
                retired.clear();
                {
                    let _guards: Vec<_> = stripes.iter().map(|&s| self.made.lock_stripe(s)).collect();
                    let mut valid = Vec::with_capacity(ready.len());
                    for (index, handle, key, src, kept, entry) in ready {
                        if self.made.get(index) == Some(key) || record_key(handle) != key {
                            continue;
                        }
                        if let Some(table) = &self.mark_views {
                            table.write(index, entry);
                        }
                        #[cfg(feature = "diagnostics")]
                        if let Some(written) = self.written.get(index as usize) {
                            written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
                        }
                        dsts.push(self.cpu(index));
                        srcs.push(src);
                        if let Some(made_twin) = self.twins.get(index as usize)
                            && made_twin.swap(false, Ordering::Relaxed)
                        {
                            if let Some(null_buf) = tpl_null_buf {
                                if let Some(table) = &self.mark_views {
                                    table.write(self.raw + index, victory_shader::emit::MARK_SINK_ENTRY);
                                }
                                dsts.push(self.cpu(self.raw + index));
                                srcs.push(null_buf);
                            } else {
                                null_buffer_view(self.at(self.raw + index));
                                self.put(self.raw + index, victory_shader::emit::MARK_SINK_ENTRY);
                            }
                        }
                        valid.push((index, key, kept));
                    }
                    copy_descriptors_batch(&host.device, &dsts, &srcs, self.step as usize);
                    for (index, key, kept) in valid {
                        self.cancel_deferred_clear(index);
                        self.set_template(index, TID_NONE);
                        self.made.set(index, key);
                        self.swap_kept_into(index, kept, &mut retired);
                        self.quick_is(index, key);
                        published += 1;
                    }
                }
                if !retired.is_empty() {
                    crate::host::retire_resources(std::mem::take(&mut retired));
                }
            }
            for slot in alias_slots {
                self.record_alias_cast_slot(slot, alias_gen_before);
            }
            for (index, stale) in all_stale {
                self.unmake_stale(index, stale);
            }
        }
        published
    }

    #[inline]
    fn has_pending_clear(&self, index: u32) -> bool {
        self.clear_epoch
            .get(index as usize)
            .is_some_and(|e| e.load(Ordering::Acquire) & 1 != 0)
    }

    /// Arms a new odd clear generation for `index`. Caller holds `self.made.lock(index)`.
    #[inline]
    fn arm_deferred_clear(&self, index: u32) -> u32 {
        let Some(slot) = self.clear_epoch.get(index as usize) else {
            return 0;
        };
        let cur = slot.load(Ordering::Relaxed);
        let next = if cur & 1 == 0 {
            cur.wrapping_add(1)
        } else {
            cur.wrapping_add(2)
        };
        slot.store(next, Ordering::Release);
        next
    }

    /// Cancels any pending deferred clear on `index` (bumping odd -> even).
    /// Returns `true` if a deferred clear had been pending. Caller holds `self.made.lock(index)`.
    #[inline]
    fn cancel_deferred_clear(&self, index: u32) -> bool {
        let Some(slot) = self.clear_epoch.get(index as usize) else {
            return false;
        };
        let cur = slot.load(Ordering::Relaxed);
        if cur & 1 != 0 {
            slot.store(cur.wrapping_add(1), Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    fn clear_epoch_matches(&self, index: u32, epoch: u32) -> bool {
        epoch != 0
            && self
                .clear_epoch
                .get(index as usize)
                .is_some_and(|e| e.load(Ordering::Acquire) == epoch)
    }

    #[inline]
    fn finish_deferred_clear(&self, index: u32, epoch: u32) {
        if let Some(slot) = self.clear_epoch.get(index as usize) {
            slot.store(epoch.wrapping_add(1), Ordering::Release);
        }
    }

    fn push_deferred_clear(&self, item: DeferredClear) {
        let mut queue = self.deferred_clears.lock().unwrap_or_else(|e| e.into_inner());
        let min_after = queue.push(item);
        self.deferred_clear_min_after.store(min_after, Ordering::Release);
    }

    /// Drains deferred live descriptor clears (`VICTORY_DESC_DEFER_CLEAR=1`)
    /// whose in-flight GPU submissions have completed (`after <= finished`).
    ///
    /// Validates both per-slot `clear_epoch` and title slot handle so reused or
    /// `KEEP_SHOWN` slots are never clobbered back to 2D black `make_null`, and
    /// batches `make_null` writes through pre-built `TID_NULL_2D` templates +
    /// `CopyDescriptors` + batched `retire_resources` to eliminate the serial
    /// `CreateShaderResourceView` CPU tax (F01 + H14).
    pub(super) fn drain_deferred_clears(&self, finished: u64) {
        if self.deferred_clear_min_after.load(Ordering::Acquire) > finished {
            return;
        }
        thread_local! {
            static DEFER_READY: std::cell::RefCell<Vec<DeferredClear>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        DEFER_READY.with_borrow_mut(|ready| {
            ready.clear();
            {
                let mut queue = self.deferred_clears.lock().unwrap_or_else(|e| e.into_inner());
                let min_after = queue.take_ready_into(finished, ready);
                self.deferred_clear_min_after.store(min_after, Ordering::Release);
            }
            if ready.is_empty() {
                return;
            }
            let mut applied_null = 0u64;
            let mut applied_stale = 0u64;
            let mut superseded = 0u64;
            let mut refs = ViewRefs::default();

            let mut null_clears: Vec<DeferredClear> = Vec::new();
            let mut stale_clears: Vec<DeferredClear> = Vec::new();
            for &c in ready.iter() {
                if c.stale_unmake {
                    stale_clears.push(c);
                } else {
                    null_clears.push(c);
                }
            }
            if ready.capacity() > 4096 {
                ready.clear();
                ready.shrink_to(4096);
            }

            if !null_clears.is_empty() {
                let tpl = (!self.sampler).then(templates).flatten();
                let device_host = tpl.and_then(|_| host());
                if let (Some(tpl), Some(host)) = (tpl, device_host) {
                    let null_2d = tpl.handle(TID_NULL_2D);
                    let null_buf = tpl.handle(TID_NULL_BUF);
                    let pub_batch = tex_pub_batch();
                    let mut dsts = Vec::with_capacity(128);
                    let mut srcs = Vec::with_capacity(128);
                    let mut stripes = Vec::with_capacity(128);
                    let mut retired = Vec::new();
                    for chunk in null_clears.chunks_mut(128) {
                        chunk.sort_unstable_by_key(|c| (c.index as usize % Made::LOCKS, c.index));
                        stripes.clear();
                        for c in chunk.iter() {
                            stripes.push(c.index as usize % Made::LOCKS);
                        }
                        stripes.dedup();
                        dsts.clear();
                        srcs.clear();
                        retired.clear();
                        {
                            let _guards: Vec<_> = stripes.iter().map(|&s| self.made.lock_stripe(s)).collect();
                            for c in chunk.iter() {
                                if !self.clear_epoch_matches(c.index, c.epoch)
                                    || self.made.get(c.index) != Some(c.expected_key)
                                {
                                    superseded += 1;
                                    continue;
                                }
                                if c.handle != 0 {
                                    let cur_key = record_key(c.handle);
                                    if cur_key != 0
                                        && refs.at(cur_key as u32, (cur_key >> 32) as u32).is_some()
                                    {
                                        // Title already wrote a live view into this slot before
                                        // `sync_heaps` mirrored it: never clobber to 2D black.
                                        superseded += 1;
                                        continue;
                                    }
                                }
                                self.finish_deferred_clear(c.index, c.epoch);
                                self.quick_is(c.index, 0);
                                self.made.set(c.index, 0);
                                self.set_template(c.index, if pub_batch { TID_NULL_2D } else { TID_NONE });
                                self.put(c.index, victory_shader::emit::MARK_SINK_ENTRY);
                                self.write_stride(c.index, 0);
                                #[cfg(feature = "diagnostics")]
                                if let Some(written) = self.written.get(c.index as usize) {
                                    written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
                                }
                                dsts.push(self.cpu(c.index));
                                srcs.push(null_2d);
                                if let Some(made_twin) = self.twins.get(c.index as usize)
                                    && made_twin.swap(false, Ordering::Relaxed)
                                {
                                    self.put(self.raw + c.index, victory_shader::emit::MARK_SINK_ENTRY);
                                    dsts.push(self.cpu(self.raw + c.index));
                                    srcs.push(null_buf);
                                }
                                self.swap_kept_into(c.index, None, &mut retired);
                                applied_null += 1;
                            }
                            if !dsts.is_empty() {
                                copy_descriptors_batch_raw(&host.device, &dsts, &srcs, self.step as usize);
                            }
                        }
                        if !retired.is_empty() {
                            crate::host::retire_resources(std::mem::take(&mut retired));
                        }
                    }
                } else {
                    for c in null_clears {
                        let _made = self.made.lock(c.index);
                        if !self.clear_epoch_matches(c.index, c.epoch)
                            || self.made.get(c.index) != Some(c.expected_key)
                        {
                            superseded += 1;
                            continue;
                        }
                        if c.handle != 0 {
                            let cur_key = record_key(c.handle);
                            if cur_key != 0 && refs.at(cur_key as u32, (cur_key >> 32) as u32).is_some() {
                                superseded += 1;
                                continue;
                            }
                        }
                        self.finish_deferred_clear(c.index, c.epoch);
                        self.quick_is(c.index, 0);
                        self.made.set(c.index, 0);
                        self.make_null(c.index);
                        applied_null += 1;
                    }
                }
            }

            for c in stale_clears {
                let _made = self.made.lock(c.index);
                if !self.clear_epoch_matches(c.index, c.epoch)
                    || self.made.get(c.index) != Some(c.expected_key)
                {
                    superseded += 1;
                    continue;
                }
                self.finish_deferred_clear(c.index, c.epoch);
                self.unmake(c.index, &mut refs);
                applied_stale += 1;
            }

            if applied_null > 0 {
                DEFER_CLEAR_STATS[2].fetch_add(applied_null, Ordering::Relaxed);
            }
            if applied_stale > 0 {
                DEFER_CLEAR_STATS[3].fetch_add(applied_stale, Ordering::Relaxed);
            }
            if superseded > 0 {
                DEFER_CLEAR_STATS[4].fetch_add(superseded, Ordering::Relaxed);
            }
        });
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        self.drain_deferred_clears(finished);
        if self.desc_fast && !tex_pub_batch() && !crate::texture::par::mt_on() {
            thread_local! {
                static FLIP_READY: std::cell::RefCell<Vec<Flip>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            return FLIP_READY.with_borrow_mut(|ready| {
                ready.clear();
                let own = std::ptr::from_ref(self) as usize;
                {
                    let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
                    if flips.is_empty() {
                        return 0;
                    }
                    let mut write_idx = 0usize;
                    for i in 0..flips.len() {
                        let f = flips[i];
                        if f.after <= finished && f.heap == own {
                            ready.push(f);
                        } else {
                            flips[write_idx] = f;
                            write_idx += 1;
                        }
                    }
                    flips.truncate(write_idx);
                }
                if ready.is_empty() {
                    return 0;
                }
                {
                    let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    if !pending.is_empty() {
                        for f in ready.iter() {
                            pending.remove(&(f.heap, f.index, f.key));
                        }
                    }
                }
                let mut flipped = 0usize;
                let mut late_flipped = 0usize;
                for &f in ready.iter() {
                    // Lock-free pre-filter before acquiring `Made` stripe lock.
                    let Some(pre_shown) = self.made.get(f.index) else {
                        continue;
                    };
                    if pre_shown == f.key {
                        continue;
                    }
                    let pre_there = pre_shown != 0 || f.late.is_some();
                    if f.key == 0 || !pre_there || record_key(f.handle) != f.key {
                        FLIPPED[1].fetch_add(1, Relaxed);
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        continue;
                    }
                    // For late placed flips, check whether ANY byte of the texture is
                    // still mapped BEFORE taking `self.made.lock(f.index)`, using O(1)
                    // endpoints check when not in placeholder views instead of walking
                    // every 64 KiB block.
                    if f.late.is_some()
                        && let Some(View::Placed(_, resource, desc)) = view_at(f.key as u32, (f.key >> 32) as u32)
                    {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let len = crate::resource::placed_bytes(&resource).unwrap_or(1) as usize;
                        let mapped_any = if len == 0 {
                            false
                        } else if let Some(there) = crate::inplace::shown_bytes(address as usize, len) {
                            there != 0
                        } else {
                            let end = (address as usize).saturating_add(len);
                            crate::texture::committed(address as *const u8, 1)
                                || crate::texture::committed((end - 1) as *const u8, 1)
                                || crate::texture::mapped_bytes(address as *const u8, len) != 0
                        };
                        if !mapped_any {
                            LATE[4].fetch_add(1, Relaxed);
                            crate::flicker_diag::note_flip_unmapped();
                            if crate::flicker_diag::tex_slot_safe() {
                                self.queue_texture_inner(f.index, true, true, crate::frame::current(), None);
                            }
                            continue;
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    let mut old_refs = ViewRefs::default();
                    let mut refs = ViewRefs::default();
                    let _made = self.made.lock(f.index);
                    let Some(shown) = self.made.get(f.index) else {
                        continue;
                    };
                    if shown == f.key {
                        continue;
                    }
                    let view = refs.at(f.key as u32, (f.key >> 32) as u32);
                    let there = shown != 0 || f.late.is_some();
                    let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                        FLIPPED[1].fetch_add(1, Relaxed);
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        continue;
                    };
                    if let Some(kept) = make_ready_for_publish(&view, self.at(f.index), finished) {
                        self.cancel_deferred_clear(f.index);
                        #[cfg(feature = "diagnostics")]
                        note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                        self.put(f.index, made_entries()[0]);
                        #[cfg(feature = "diagnostics")]
                        let was = shown;
                        self.quick_is(f.index, 0);
                        self.set_template(f.index, TID_NONE);
                        self.made.set(f.index, f.key);
                        self.keep(f.index, kept);
                        self.quick_is(f.index, f.key);
                        self.note_tlas_slot(f.index, None);
                        #[cfg(feature = "diagnostics")]
                        if f.late.is_some() && was != 0
                            && let Some(old) = old_refs.at(was as u32, (was >> 32) as u32)
                        {
                            same_bytes(&old, &view);
                        }
                        if let Some(since) = f.late {
                            let frames = crate::frame::current().saturating_sub(since);
                            let n = LATE[0].fetch_add(1, Relaxed) + 1;
                            let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                            let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                            if n == 1 || n.is_multiple_of(5000) {
                                tracing::info!(
                                    "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                                    all as f64 / n as f64,
                                    LATE[3].load(Relaxed),
                                    LATE[4].load(Relaxed)
                                );
                            }
                            late_flipped += 1;
                        } else {
                            flipped += 1;
                        }
                    } else {
                        // The host texture was evicted, deferred, or replaced by an
                        // unuploaded `want_level` copy before this flip ran; re-queue
                        // outside `self.made` so the slot does not strand on `neutral()`.
                        drop(_made);
                        queue_aborted_ahead(own, f.index, f.handle, f.key);
                    }
                }
                if ready.capacity() > 4096 {
                    ready.clear();
                    ready.shrink_to(4096);
                }
                FLIPPED[0].fetch_add(flipped as u64, Relaxed);
                flipped + late_flipped
            });
        }
        let fast = crate::heap_marks::indirect_heap_fast() || self.desc_fast;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            if fast {
                let mut ready = Vec::new();
                let mut i = 0;
                while i < flips.len() {
                    if flips[i].after <= finished && flips[i].heap == own {
                        ready.push(flips.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
                ready
            } else {
                let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                    flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
                *flips = wait;
                ready
            }
        };
        if fast && ready.is_empty() {
            return 0;
        }
        // Held back by `show_new_later`: no longer once flipped.
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        if tex_pub_batch()
            && !self.sampler
            && staged(false, 0).is_some()
            && let Some(total) = self.texture_slots_flip_batched(&ready, finished)
        {
            return total;
        }
        let own = std::ptr::from_ref(self) as usize;
        let apply_flip = |f: &Flip| -> (usize, usize) {
            #[cfg(feature = "diagnostics")]
            let mut old_refs = ViewRefs::default();
            let mut refs = ViewRefs::default();
            let made_guard = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                return (0, 0);
            };
            if shown == f.key {
                return (0, 0);
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = refs.at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                return (0, 0);
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    crate::flicker_diag::note_flip_unmapped();
                    if crate::flicker_diag::tex_slot_safe() {
                        // Drop the slot lock before re-entering the texture queue
                        // (hand-ported from FoxHound 771655c + 1d3c8d7).
                        drop(made_guard);
                        self.queue_texture_inner(f.index, true, true, crate::frame::current(), None);
                    }
                    return (0, 0);
                }
            }
            if let Some(kept) = make_ready_for_publish(&view, self.at(f.index), finished) {
                self.cancel_deferred_clear(f.index);
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index, made_entries()[0]);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.set_template(f.index, TID_NONE);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0
                    && let Some(old) = old_refs.at(was as u32, (was >> 32) as u32)
                {
                    same_bytes(&old, &view);
                }
                if let Some(since) = f.late {
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                    return (0, 1);
                }
                return (1, 0);
            }
            // The host texture was evicted or deferred before this flip ran;
            // re-queue the slot outside `self.made` so it rebuilds instead of
            // staying permanently on `neutral()` or an older low-res mip.
            drop(made_guard);
            queue_aborted_ahead(own, f.index, f.handle, f.key);
            (0, 0)
        };
        let mut flipped = 0;
        let mut late_flipped = 0;
        if crate::texture::par::mt_on() && ready.len() >= crate::texture::par::MIN_SLOTS {
            let (unique, dups) = crate::texture::par::partition_distinct_slots(ready, |f| f.index);
            if unique.len() >= 2 {
                let threads = crate::texture::par::threads();
                let next = std::sync::atomic::AtomicUsize::new(0);
                let par_flipped = std::sync::atomic::AtomicUsize::new(0);
                let par_late = std::sync::atomic::AtomicUsize::new(0);
                let workers = threads.min(unique.len()).max(1);
                crate::land::each_texpar(threads, workers, &|_| {
                    let _in_pass = crate::texture::par::enter_worker_in_pass();
                    let (mut lf, mut ll) = (0usize, 0usize);
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= unique.len() {
                            break;
                        }
                        let (a, b) = apply_flip(&unique[i]);
                        lf += a;
                        ll += b;
                    }
                    if lf != 0 {
                        par_flipped.fetch_add(lf, Relaxed);
                    }
                    if ll != 0 {
                        par_late.fetch_add(ll, Relaxed);
                    }
                });
                flipped += par_flipped.load(Relaxed);
                late_flipped += par_late.load(Relaxed);
            } else {
                for f in &unique {
                    let (a, b) = apply_flip(f);
                    flipped += a;
                    late_flipped += b;
                }
            }
            for f in &dups {
                let (a, b) = apply_flip(f);
                flipped += a;
                late_flipped += b;
            }
        } else {
            for f in &ready {
                let (a, b) = apply_flip(f);
                flipped += a;
                late_flipped += b;
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// Two-phase batched flip for `VICTORY_TEX_PUB_BATCH=1`: resolves/caches
    /// SRVs off-lock in chunks of 128, acquires ascending `Made` stripe locks,
    /// commits all descriptors in one `CopyDescriptors` call, restores
    /// `quick_is(index, key)`, and retires replaced resources in one batch.
    fn texture_slots_flip_batched(&self, ready: &[Flip], finished: u64) -> Option<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let host = host()?;
        if ready.is_empty() {
            return Some(0);
        }
        let mut flipped = 0usize;
        let mut late_flipped = 0usize;
        let mut dsts = Vec::with_capacity(128);
        let mut srcs = Vec::with_capacity(128);
        let mut stripes = Vec::with_capacity(128);
        let mut retired = Vec::new();
        let track_alias = !self.sampler && crate::resource::alias_cast_on();
        for chunk in ready.chunks(128) {
            let alias_gen_before = if track_alias { crate::resource::alias_cast_gen() } else { 0 };
            let mut alias_slots = Vec::new();
            let mut refs = ViewRefs::default();
            let mut seen_slots = std::collections::HashSet::with_capacity(chunk.len());
            let mut prepared: Vec<(Flip, D3D12_CPU_DESCRIPTOR_HANDLE, Option<ID3D12Resource>, [u32; 2])> =
                Vec::with_capacity(chunk.len());
            let mut missed = Vec::new();
            let mut unmapped_requeue = Vec::new();
            with_srv_cache(|cache| {
                cache.begin_batch();
                for &f in chunk {
                    let Some(shown) = self.made.get(f.index) else {
                        continue;
                    };
                    if shown == f.key {
                        continue;
                    }
                    let there = shown != 0 || f.late.is_some();
                    if f.key == 0 || !there || record_key(f.handle) != f.key {
                        FLIPPED[1].fetch_add(1, Relaxed);
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        continue;
                    }
                    if !seen_slots.insert(f.index) {
                        // A second flip for the same slot and same key in one batch
                        // would observe `shown == f.key` sequentially and be a no-op.
                        continue;
                    }
                    let Some(view) = refs.at(f.key as u32, (f.key >> 32) as u32) else {
                        FLIPPED[1].fetch_add(1, Relaxed);
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        continue;
                    };
                    if f.late.is_some()
                        && let View::Placed(_, resource, desc) = &view
                    {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                        if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                            LATE[4].fetch_add(1, Relaxed);
                            crate::flicker_diag::note_flip_unmapped();
                            if crate::flicker_diag::tex_slot_safe() {
                                unmapped_requeue.push(f.index);
                            }
                            continue;
                        }
                    }
                    let resolved = match placed_texture_ready(&view, finished) {
                        Ok(resolved) => resolved,
                        Err(()) => {
                            missed.push((f.index, f.handle, f.key));
                            continue;
                        }
                    };
                    let stage_view = resolved.as_ref().unwrap_or(&view);
                    if track_alias {
                        LAST_MADE_R9G9B9E5_PLACED.set(false);
                    }
                    if let Some((src, kept, entry)) = cache.stage_make(stage_view) {
                        if track_alias && LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                            alias_slots.push(f.index);
                        }
                        prepared.push((f, src, kept, entry));
                    } else {
                        missed.push((f.index, f.handle, f.key));
                    }
                }
            })?;
            if !unmapped_requeue.is_empty() {
                let frame = crate::frame::current();
                for index in unmapped_requeue {
                    self.queue_texture_inner(index, true, true, frame, None);
                }
            }
            if !missed.is_empty() {
                let own = std::ptr::from_ref(self) as usize;
                for (index, handle, key) in missed {
                    queue_aborted_ahead(own, index, handle, key);
                }
            }
            if prepared.is_empty() {
                continue;
            }
            prepared.sort_unstable_by_key(|(f, ..)| (f.index as usize % Made::LOCKS, f.index));
            stripes.clear();
            for (f, ..) in &prepared {
                stripes.push(f.index as usize % Made::LOCKS);
            }
            stripes.dedup();
            dsts.clear();
            srcs.clear();
            retired.clear();
            let mut committed_lates = Vec::new();
            {
                let _guards: Vec<_> = stripes.iter().map(|&s| self.made.lock_stripe(s)).collect();
                let mut valid = Vec::with_capacity(prepared.len());
                for (f, src, kept, entry) in prepared {
                    let Some(shown) = self.made.get(f.index) else {
                        continue;
                    };
                    if shown == f.key {
                        continue;
                    }
                    let there = shown != 0 || f.late.is_some();
                    if f.key == 0 || !there || record_key(f.handle) != f.key {
                        FLIPPED[1].fetch_add(1, Relaxed);
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        continue;
                    }
                    #[cfg(feature = "diagnostics")]
                    note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                    if let Some(table) = &self.mark_views {
                        table.write(f.index, entry);
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(written) = self.written.get(f.index as usize) {
                        written.store(crate::host::coarse_ms() as u32, Relaxed);
                    }
                    dsts.push(self.cpu(f.index));
                    srcs.push(src);
                    valid.push((f, kept));
                }
                copy_descriptors_batch(&host.device, &dsts, &srcs, self.step as usize);
                for (f, kept) in valid {
                    self.cancel_deferred_clear(f.index);
                    self.set_template(f.index, TID_NONE);
                    self.made.set(f.index, f.key);
                    self.swap_kept_into(f.index, kept, &mut retired);
                    self.quick_is(f.index, f.key);
                    if let Some(since) = f.late {
                        late_flipped += 1;
                        committed_lates.push(since);
                    } else {
                        flipped += 1;
                    }
                }
            }
            for slot in alias_slots {
                self.record_alias_cast_slot(slot, alias_gen_before);
            }
            if !retired.is_empty() {
                crate::host::retire_resources(std::mem::take(&mut retired));
            }
            if !committed_lates.is_empty() {
                let cur_frame = crate::frame::current();
                for since in committed_lates {
                    let frames = cur_frame.saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        Some(flipped + late_flipped)
    }

    /// Batched `show_later` used inside `heap_textures` when
    /// `VICTORY_TEX_PUB_BATCH=1`: buffers neutral template writes and
    /// `TextureQueue` ops into `batch`.
    fn show_later_batched(
        &self,
        index: u32,
        handle: u64,
        uploaded: Option<u64>,
        batch: &mut PublishBatch<'_>,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = uploaded.unwrap_or_else(|| record_key(handle));
        let view = view_held_at(key as u32, (key >> 32) as u32);
        let (true, Some((view, _refs))) = (key != 0, view) else {
            return false;
        };
        let Some(tpl) = templates() else {
            return self.show_later(index, handle, uploaded);
        };
        let mut old_refs = ViewRefs::default();
        let mut need_flush = false;
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key || (uploaded.is_some() && record_key(handle) != key) {
                return false;
            }
            self.cancel_deferred_clear(index);
            let stale = self.note_buffer_inner(index, Some(&view), true, Some(&mut batch.queue_batch));
            let old = old_refs.at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| kept_meanwhile(&old, &view));
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                let tid = neutral_template_id(&view);
                let has_tex = template_kept(tid, tpl.has_neutral).is_some();
                if shown == 0 && self.template_of(index) == tid {
                    TEX_PUB_STATS[2].fetch_add(1, Relaxed);
                    LATE[3].fetch_add(u64::from(has_tex), Relaxed);
                } else {
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    self.set_template(index, TID_NONE);
                    LATE[3].fetch_add(u64::from(has_tex), Relaxed);
                    batch.neutrals.push((index, handle, key, tid));
                    need_flush = batch.neutrals.len() >= PublishBatch::NEUTRAL_LIMIT;
                }
            }
            stale
        };
        self.unmake_stale(index, stale);
        if need_flush {
            batch.flush_neutrals();
        }
        true
    }

    /// For `crate::resource::slot_evict` (`VICTORY_SLOT_EVICT=1`; memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0):
    /// every slot (title or dynamic) showing one of the host textures `raws`
    /// (raw pointers), as (index, raw, whether letting it go is safe, whether
    /// a draw's table showed it after frame `cutoff`). Safe: a title slot a
    /// draw read through a table lately, which that draw makes again by
    /// itself (`HostHeap::mirror_after`). Slots only shaders pick by index
    /// (nothing would make them again) and dynamic ones (a list not yet
    /// reset) are not. The second answer is the slot's table stamp
    /// ([`seen_since`]): a texture a draw reads through a table every frame
    /// never asks for its host copy again, so its last use says nothing of
    /// that.
    pub(crate) fn slots_showing(
        &self,
        raws: &std::collections::HashSet<usize>,
        frame: u64,
        cutoff: u64,
    ) -> Vec<(u32, usize, bool, bool, bool)> {
        let mut out: Vec<_> = self.kept
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                // (A lock to a slot: see `kept`.)
                let raw = {
                    let r = slot.lock().unwrap_or_else(|e| e.into_inner());
                    windows::core::Interface::as_raw(r.as_ref()?) as usize
                };
                raws.contains(&raw).then(|| {
                    let i = i as u32;
                    let title = i < self.count && !self.sampler;
                    let ok = title && self.tabled_lately(i, frame);
                    // The fifth: a title slot shaders pick by index (no
                    // table showed it lately).
                    (i, raw, ok, seen_since(self.tabled_stamp(i), cutoff, frame), title && !ok)
                })
            })
            .collect();
        if self.dynamic_refs.is_some() {
            for (d, slot) in self.dynamic_kept.iter().enumerate() {
                let raw = keep_ref_local::load_raw(slot);
                if raw != 0 && raws.contains(&raw) {
                    out.push((self.count + d as u32, raw, false, false, false));
                }
            }
        }
        out
    }

    /// As [`HostHeap::slots_showing`] for off-thread / aside slot eviction
    /// (`VICTORY_SLOT_EVICT_ASIDE` / `VICTORY_SWEEP_OFF_THREAD`): carries each
    /// slot's `Made` key (0 for dynamic slots past `count`, which still report
    /// so they keep blocking eviction) and treats any previously-tabled title
    /// slot as re-creatable by a draw.
    pub(crate) fn slots_showing_checked(
        &self,
        raws: &std::collections::HashSet<usize>,
        frame: u64,
        cutoff: u64,
    ) -> Vec<(u32, usize, u64, bool, bool, bool)> {
        let mut out: Vec<_> = self.kept
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                let i = i as u32;
                let (raw, key) = {
                    let r = slot.lock().unwrap_or_else(|e| e.into_inner());
                    let raw = windows::core::Interface::as_raw(r.as_ref()?) as usize;
                    if !raws.contains(&raw) {
                        return None;
                    }
                    // A concurrent write may still be in progress; commit
                    // re-checks both under the Made lock. Dynamic slots (past
                    // `count`) have no Made key and report key 0 so they still
                    // block eviction.
                    (raw, self.made.get(i).unwrap_or(0))
                };
                let title = i < self.count && !self.sampler;
                let ok = title && tabled_out() && self.tabled_stamp(i) != 0;
                Some((i, raw, key, ok, seen_since(self.tabled_stamp(i), cutoff, frame), title && !ok))
            })
            .collect();
        if self.dynamic_refs.is_some() {
            for (d, slot) in self.dynamic_kept.iter().enumerate() {
                let raw = keep_ref_local::load_raw(slot);
                if raw != 0 && raws.contains(&raw) {
                    out.push((self.count + d as u32, raw, 0, false, false, false));
                }
            }
        }
        out
    }

    /// Re-checks one slot found by [`HostHeap::slots_showing_checked`] when
    /// the look ran aside (`VICTORY_SLOT_EVICT_ASIDE`): same heap identity,
    /// same `Made` key, same host texture `raw`, not seen by a table since
    /// `cutoff`, and still of the expected kind.
    pub(crate) fn slot_still_evictable(&self, slot: &super::EvictionSlot, raw: usize, frame: u64, cutoff: u64) -> bool {
        let index = slot.index;
        let title = index < self.count && !self.sampler;
        let stamp = self.tabled_stamp(index);
        let ok = title && tabled_out() && stamp != 0;
        self.id == slot.heap_id
            && self.made.get(index) == Some(slot.key)
            && self.raw_in(index) == Some(raw)
            && !seen_since(stamp, cutoff, frame)
            && if slot.indexed { title && !ok } else { ok }
    }

    #[cfg(test)]
    pub(crate) fn lock_made_for_test(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.made.lock(index)
    }

    #[cfg(test)]
    pub(crate) fn clear_made_key_for_test(&self, index: u32) {
        self.cancel_deferred_clear(index);
        self.quick_is(index, 0);
        self.made.set(index, 0);
        self.set_template(index, TID_NONE);
    }

    /// Identity-checked, non-blocking variant of [`HostHeap::texture_slot_evicted`]
    /// for `VICTORY_SLOT_EVICT_ASIDE` / `VICTORY_SWEEP_OFF_THREAD`: always
    /// try-locks `Made`, verifies `heap_id`, `Made` key, and `raw` under the
    /// lock, and retains an invalidated slot (`key == 0`) that still views `raw`.
    /// Returns `Some(true)` if reset, `Some(false)` if already gone, `None` if
    /// busy or changed (caller must keep the host texture).
    pub(crate) fn texture_slot_evicted_checked(
        &self,
        slot: &super::EvictionSlot,
        raw: usize,
        refs: &mut ViewRefs,
    ) -> Option<bool> {
        if self.id != slot.heap_id {
            return None;
        }
        let index = slot.index;
        let _made = self.made.try_lock(index)?;
        let key = self.made.get(index).unwrap_or(0);
        if key == 0 {
            // `make_again` can invalidate the key while keeping the old view.
            return (self.raw_in(index) != Some(raw)).then_some(false);
        }
        if key != slot.key || self.raw_in(index) != Some(raw) {
            return None;
        }
        self.texture_slot_here(index);
        self.unmake(index, refs);
        Some(true)
    }

    /// Title slot `index`, picked by index, was put back to null by slot
    /// eviction and a shader has read it since (`crate::sampled`): it is
    /// queued as a title write now is, so that the pass over textures
    /// picked by index makes its texture and the slot again.
    pub(crate) fn texture_slot_sampled_again(&self, index: u32) {
        let frame = crate::frame::current();
        if let Some(ingress) = &self.ingress {
            ingress.push_write(&self.marks, index, frame, 0, false);
            return;
        }
        if queue_snapshot_active()
            || self.slot_state.get(index as usize).is_some_and(|a| a.load(Ordering::Acquire) != 0)
        {
            self.bump_slot_state(index, true);
        }
        self.queue(super::queue_site::WRITE).written(index, frame, 0, false);
    }

    /// Title slot `index` goes back to null at once, its host copy about to
    /// be let go by `crate::resource::slot_evict` (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0): as
    /// [`HostHeap::texture_slot_gone`] without its wait, for the copy is
    /// there and goes now. True if the slot was made; `None` if, with
    /// `try_only`, another thread holds the slot's lock, and nothing was done.
    ///
    /// `try_only` (`VICTORY_SLOT_EVICT_TRY=1`, upstream cf338eab): not waited
    /// for. The caller holds the table of textures (`crate::resource::textures`),
    /// and a thread making a slot takes that table under the slot's lock
    /// (`mirror_inner` -> `begun_before` -> `texture_at` -> `hand_out_resource`):
    /// waiting here, the two waited for each other for ever (an RTX 5070 Ti
    /// froze twice, 2026-11-28, `VICTORY_SAMPLED_EVICT=1`). A slot being made
    /// is in use, so it is not one to let go.
    ///
    /// With `try_only`, also `expected`: the raw host texture the census saw
    /// in the slot. A writer installs a slot's texture under the same lock
    /// (`mirror_inner`), so one that showed another texture by then is left
    /// as it is (it was reset, and recorded as waiting for the old texture,
    /// before: a texture just put there went missing).
    /// What the slot held is moved into `refs`, to be let go after the
    /// caller releases its locks (`ViewRefs`).
    pub(crate) fn texture_slot_evicted(
        &self,
        index: u32,
        try_only: bool,
        expected: Option<usize>,
        refs: &mut ViewRefs,
    ) -> Option<bool> {
        let _made = if try_only { self.made.try_lock(index)? } else { self.made.lock(index) };
        if self.made.get(index).is_none_or(|key| key == 0) {
            return Some(false);
        }
        if try_only {
            let shows = self.kept.get(index as usize).and_then(|slot| {
                let slot = slot.lock().unwrap_or_else(|e| e.into_inner());
                slot.as_ref().map(|r| windows::core::Interface::as_raw(r) as usize)
            });
            if expected.is_none() || shows != expected {
                return Some(false);
            }
        }
        // (A wait of `texture_slot_gone` begun for this slot is over.)
        self.texture_slot_here(index);
        self.unmake(index, refs);
        Some(true)
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        if (crate::heap_marks::indirect_heap_fast() || self.desc_fast) && self.away_len.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() && away.remove(&index).is_some() {
            self.away_len.store(away.len(), Ordering::Release);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32, refs: &mut ViewRefs) {
        self.cancel_deferred_clear(index);
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        if tex_pub_batch()
            && !self.sampler
            && staged(false, 0).is_some()
            && let Some(tpl) = templates()
        {
            let tid = match refs.at(key as u32, (key >> 32) as u32) {
                Some(view) => neutral_template_id(&view),
                None => TID_NULL_2D,
            };
            self.write_template_direct(index, tid, tpl);
            self.write_stride(index, 0);
            return;
        }
        self.set_template(index, TID_NONE);
        let kept = match refs.at(key as u32, (key >> 32) as u32) {
            Some(view) => neutral_for(&view, self.at(index)),
            None => {
                null_view(self.at(index));
                None
            }
        };
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, kept);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        if stale.is_empty() {
            return;
        }
        if !self.sampler && desc_defer_clear() {
            let (started, finished) = crate::host::submissions();
            if started > finished {
                let mut armed = Vec::new();
                for (slot, key) in stale {
                    if slot == index || key == 0 {
                        continue;
                    }
                    let _made = self.made.lock(slot);
                    if self.made.get(slot) == Some(key) && !self.has_pending_clear(slot) {
                        let epoch = self.arm_deferred_clear(slot);
                        if epoch != 0 {
                            armed.push(DeferredClear {
                                after: started,
                                index: slot,
                                handle: 0,
                                expected_key: key,
                                epoch,
                                stale_unmake: true,
                            });
                        }
                    }
                }
                if !armed.is_empty() {
                    let added = armed.len() as u64;
                    let mut queue = self.deferred_clears.lock().unwrap_or_else(|e| e.into_inner());
                    let mut min_after = queue.min_after();
                    for item in armed {
                        min_after = queue.push(item);
                    }
                    self.deferred_clear_min_after.store(min_after, Ordering::Release);
                    drop(queue);
                    DEFER_CLEAR_STATS[1].fetch_add(added, Ordering::Relaxed);
                }
                return;
            }
        }
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let mut refs = ViewRefs::default();
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot, &mut refs);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in_as(index, read, frame, tabled_reread() || tex_skip() || self.desc_fast);
    }

    /// [`HostHeap::tabled_in`], with [`tabled_reread`] as `reread` says.
    fn tabled_in_as(&self, index: u32, read: bool, frame: u64, reread: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                if let Some(ingress) = &self.ingress {
                    if self.queued(index) == Some(false) {
                        not_taken(super::queue_site::TABLE);
                        return;
                    }
                    if !ingress.push_remove(&self.marks, index, true, false) {
                        not_taken(super::queue_site::TABLE);
                    }
                    return;
                }
                if self.slot_state_keeps(index) {
                    self.bump_slot_state(index, false);
                }
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    not_taken(super::queue_site::TABLE);
                    return;
                }
                let mut textures = self.queue(super::queue_site::TABLE);
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        } else if tabled_out() && reread {
            if let Some(ingress) = &self.ingress {
                if self.queued(index) == Some(true)
                    && !ingress.push_remove(&self.marks, index, true, true)
                {
                    not_taken(super::queue_site::TABLE);
                }
                return;
            }
            if self.slot_state_keeps(index) {
                self.bump_slot_state(index, false);
            }
            if self.queued(index) == Some(true) {
                // Read again in the frame of its first read, and queued since
                // that read (the title wrote it again, due `TABLED_GRACE` frames
                // on): this draw brought it up to date too. Asked by the marks
                // alone (without them, every read would take the lock).
                let mut textures = self.queue(super::queue_site::TABLE);
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                    TABLED_WRITES[2].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` is in the queue of textures picked by
    /// index, by its marks ([`QueueMarks`]; false if they are not used).
    pub(crate) fn texture_slot_queued(&self, index: u32) -> bool {
        self.queued(index) == Some(true)
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    #[cfg(test)]
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        self.queue_texture_inner(index, texture, seen, frame, None);
    }

    fn slot_state_keeps(&self, index: u32) -> bool {
        self.slot_state
            .get(index as usize)
            .is_some_and(|a| a.load(std::sync::atomic::Ordering::Acquire) & 1 != 0)
    }

    fn bump_slot_state(&self, index: u32, keeps: bool) -> u32 {
        let Some(atom) = self.slot_state.get(index as usize) else {
            return u32::from(keeps);
        };
        let mut prev = atom.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let next = (prev.wrapping_add(2) & !1) | u32::from(keeps);
            match atom.compare_exchange_weak(
                prev,
                next,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // Pairs with `QueueBatch::apply`'s `SeqCst` fence so Dekker ordering
                    // holds against `QueueMarks` `Release`/`Acquire` accesses under the lock.
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    return next;
                }
                Err(cur) => prev = cur,
            }
        }
    }

    fn queue_texture_inner(
        &self,
        index: u32,
        texture: bool,
        seen: bool,
        frame: u64,
        mut batch: Option<&mut QueueBatch>,
    ) {
        // If `batch` already buffers an earlier op for `index`, flush first so
        // `self.marks` and `self.queued` reflect that prior op before we decide.
        if let Some(batch) = batch.as_deref_mut()
            && batch.has_slot(index)
        {
            batch.flush(self);
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let keeps = texture && !read_now;
        // Nothing changes when a slot made (not written) is one the queue
        // holds: it stays as it is (`TextureQueue::written`); or when the
        // slot is to leave a queue that does not hold it. (A write always
        // changes the queue.)
        let unchanged_if_queued = match (keeps, seen) {
            (true, true) => Some(true),
            (true, false) => None,
            (false, _) => Some(false),
        };
        if let Some(ingress) = &self.ingress {
            if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
                not_taken(super::queue_site::WRITE);
                return;
            }
            if keeps {
                let due = if lately && !seen {
                    TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    frame + TABLED_GRACE
                } else {
                    0
                };
                if !ingress.push_write(&self.marks, index, frame, due, seen) {
                    not_taken(super::queue_site::WRITE);
                }
            } else if !ingress.push_remove(&self.marks, index, false, false) {
                not_taken(super::queue_site::WRITE);
            }
            return;
        }
        let slot_cur = self
            .slot_state
            .get(index as usize)
            .map(|a| a.load(std::sync::atomic::Ordering::Acquire));
        let use_state = queue_snapshot_active() || batch.is_some() || slot_cur.is_some_and(|s| s != 0);
        let state = if use_state {
            let slot_keeps_matches = slot_cur.is_none_or(|s| (s & 1 != 0) == keeps);
            if slot_keeps_matches && unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
                not_taken(super::queue_site::WRITE);
                return;
            }
            self.bump_slot_state(index, keeps)
        } else {
            0
        };
        if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
            not_taken(super::queue_site::WRITE);
            return;
        }
        if let Some(batch) = batch {
            if keeps {
                let due = if lately && !seen {
                    TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    frame + TABLED_GRACE
                } else {
                    0
                };
                batch.push(self, QueueOp::Write { index, state, frame, due, seen });
                return;
            }
            // Capture the write number under the slot's `Made` lock so a
            // deferred removal can never clobber a newer concurrent write.
            match self.texture_slot_write(index) {
                Some(0) => {
                    not_taken(super::queue_site::WRITE);
                    return;
                }
                Some(write) => {
                    batch.push(self, QueueOp::RemoveIf { index, state, write, frame });
                    return;
                }
                None => {}
            }
        }
        let mut textures = self.queue(super::queue_site::WRITE);
        if keeps {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Reusable-buffer version of [`HostHeap::buffer_slots`].
    pub(crate) fn buffer_slots_into(&self, out: &mut Vec<u32>) {
        self.buffers.all_into(out);
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// Reusable-buffer bitmask version of [`HostHeap::buffer_slots_of`].
    pub(crate) fn buffer_slots_of_into(&self, part: u32, parts: u32, out: &mut Vec<u32>) {
        self.buffers.all_of_into(part, parts, out);
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Reusable-buffer version of [`HostHeap::buffer_changes`].
    pub(crate) fn buffer_changes_into(&self, out: &mut Vec<u32>) {
        self.changed.take_into(out);
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_inner(index, view, seen, None)
    }

    fn note_buffer_inner(
        &self,
        index: u32,
        view: Option<&View>,
        seen: bool,
        batch: Option<&mut QueueBatch>,
    ) -> Vec<(u32, u64)> {
        self.note_buffer_at(index, view, seen, crate::frame::current(), batch)
    }

    fn note_buffer_at(
        &self,
        index: u32,
        view: Option<&View>,
        seen: bool,
        frame: u64,
        mut batch: Option<&mut QueueBatch>,
    ) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        self.queue_texture_inner(index, texture, seen, frame, batch.as_deref_mut());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, frame) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let track_live = crate::shadow::stream_bound() && crate::shadow::vehicle_stream_safe();
        let mut left_starts: Vec<u64> = Vec::new();
        let mut entered_start: Option<u64> = None;
        let stale = if placed_view.is_none() && !in_spans(index) && (spans_quick() || self.desc_fast) {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let changes = placed.note_with_changes(index, start, end, !seen, track_live);
                    placed.shows(index, first, held);
                    if track_live {
                        left_starts = changes.left_starts;
                        entered_start = changes.entered_start;
                    }
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    changes.stale_slots.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    if let Some(old_start) = placed.forget(index)
                        && track_live
                    {
                        left_starts.push(old_start);
                    }
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if track_live {
            if let Some(entered) = entered_start {
                crate::texture::live_placed_restore(entered as usize);
            }
            for left in left_starts {
                if crate::texture::live_placed_has_start(left as usize) && first_viewed(left).is_none() {
                    crate::texture::live_placed_dormant(left as usize);
                }
            }
        }
        if !stale.is_empty() {
            // Flush any buffered writes from this batch before checking marks
            // and removing stale slots, so an earlier write in the same batch
            // cannot resurrect a stale slot after this removal.
            if let Some(batch) = batch {
                batch.flush(self);
            }
            if let Some(ingress) = &self.ingress {
                STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
                let mut pushed_any = false;
                for &(slot, _) in &stale {
                    if self.queued(slot) != Some(false)
                        && ingress.push_remove(&self.marks, slot, false, false)
                    {
                        pushed_any = true;
                    }
                }
                if !pushed_any {
                    not_taken(super::queue_site::STALE);
                }
            } else {
                for &(slot, _) in &stale {
                    if self.slot_state_keeps(slot) {
                        self.bump_slot_state(slot, false);
                    }
                }
                STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
                // Only the ones the queue may hold.
                let queued: Vec<u32> = stale.iter().map(|&(slot, _)| slot).filter(|&slot| self.queued(slot) != Some(false)).collect();
                if queued.is_empty() {
                    not_taken(super::queue_site::STALE);
                } else {
                    let mut textures = self.queue(super::queue_site::STALE);
                    for slot in queued {
                        textures.remove(slot);
                    }
                }
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap. With
    /// `retire_resources` (`VICTORY_DYNAMIC_LET_GO=1`, decided by the caller
    /// [`crate::descriptor::release_dynamic`]) the resources the given slots
    /// were keeping go to [`crate::host::retire_resources`] now instead of
    /// when the slot is next made: only for a recording that cannot run
    /// again. Without it, exactly the stable body.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32, retire_resources: bool) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        if !retire_resources {
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let end = (at + n).min(self.dynamic) as usize;
            if let Some(slots) = guard.1.get_mut(at as usize..end) {
                let given = slots.iter().filter(|taken| **taken).count() as u32;
                self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
                self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                slots.fill(false);
            }
            return;
        }
        if let Some(refs) = &self.dynamic_refs {
            keep_ref_local::flush_current_for(self.id);
            let mut deltas = std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::<crate::host::AddressHash>::default(),
            );
            {
                let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
                let end = at.saturating_add(n).min(self.dynamic) as usize;
                let Some(slots) = guard.1.get_mut(at as usize..end) else {
                    return;
                };
                let mut given = 0;
                let mut gone = Vec::new();
                for (i, (taken, dyn_slot)) in slots.iter_mut().zip(&self.dynamic_kept[at as usize..]).enumerate() {
                    if std::mem::take(taken) {
                        given += 1;
                        let old_raw = keep_ref_local::swap_slot(dyn_slot, 0);
                        if old_raw != 0 {
                            *deltas.entry(old_raw).or_insert(0) -= 1;
                            gone.push(first + i as u32);
                        }
                    }
                }
                self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
                self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                for index in gone {
                    self.make_null(index);
                }
            }
            let mut retired = Vec::new();
            refs.apply_release_deltas(deltas, &mut retired);
            crate::host::retire_resources(retired);
            return;
        }
        let mut retired = Vec::new();
        {
            // Lock order: `next`, then each slot's `kept` (nothing takes
            // `next` while holding a `kept` lock).
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let end = at.saturating_add(n).min(self.dynamic) as usize;
            let Some(slots) = guard.1.get_mut(at as usize..end) else {
                return;
            };
            let mut given = 0;
            let mut gone = Vec::new();
            for (i, (taken, kept)) in slots.iter_mut().zip(&self.kept[first as usize..]).enumerate() {
                if std::mem::take(taken) {
                    given += 1;
                    // Take the owner before another allocation can publish a
                    // new one in this slot (`next` is still held).
                    let mut slot = kept.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(resource) = slot.take() {
                        if let Some(identity) = self.dynamic_identity.get(at as usize + i) {
                            identity.store(0, std::sync::atomic::Ordering::Release);
                        }
                        retired.push(resource);
                        gone.push(first + i as u32);
                    }
                }
            }
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            // A slot shows nothing it does not hold: the descriptor (and its
            // raw twin) would name the resource after it is freed, and a
            // shader that picks the slot by an index it computes from wrong
            // data reads it through there (session n02, see
            // [`HostHeap::constant_at`]). Still under `next`: nobody else
            // has the slot yet, and the recording that named it cannot run.
            for index in gone {
                self.make_null(index);
            }
        }
        // With `next` and the slot locks let go: the resources wait in the
        // retirement queue until every submission begun or queued now has
        // finished (and `VICTORY_BURY_LAG` more), as a slot made again
        // retires what it held ([`HostHeap::keep_ref_into`]).
        crate::host::retire_resources(retired);
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let mut twin_written = false;
        let kept = make_twinned_recorded(view, self.at(index), self.twin(index), &mut twin_written);
        let entries = made_entries();
        let stand_in = if kept.is_none() {
            neutral_for(view, self.at(index))
        } else {
            None
        };
        self.put(index, entries[0]);
        self.twin_made(index, kept.is_some() && twinned(view) && (twin_written || !twin_clear()), entries[1]);
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        self.keep(index, kept.flatten().or(stand_in));
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        batch: Option<&mut TableBatch>,
        counts: &mut crate::cpu_counts::Table,
    ) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            let cast_gen = if crate::resource::alias_cast_on() {
                crate::resource::alias_cast_gen()
            } else {
                0
            };
            if views.recording != recording || views.cast_gen != cast_gen {
                views.recording = recording;
                views.cast_gen = cast_gen;
                views.made.clear();
            }
            if let Some(made) = views.made.get(&words) {
                return Some(self.emit_listed(index, made, views, twin_clear(), batch, counts));
            }
            let (view, _refs) = view_held_at(words[1], words[2])?;
            let at = 2 * views.made.len() as u32;
            // (A constant buffer's bytes are copied for each draw; under
            // `VICTORY_RT_SHADOW_FIX=1`, TLAS SRVs are also resolved directly.)
            if at >= ListViews::SLOTS || list_views_skips_view(&view, crate::hwrt::rt_shadow_fix()) {
                return None;
            }
            let twin = twinned(&view);
            let mut twin_written = false;
            let kept = views.with_slots(at, || {
                make_twinned_recorded(&view, views.slot(at), Some(views.slot(at + 1)), &mut twin_written)
            })?;
            // The mark entries of the two descriptors just made there (the
            // twin's moved and raw: its own).
            let [mark, twin_mark] = made_entries();
            let stride_word = view_stride_word(&view);
            let listed = Listed {
                kind: crate::draw::view_kind(&view),
                texture: is_texture_view(&view),
                ready: (0, 0, false),
                tabled: None,
            };
            let entry = ListView { view, at, twin, twin_written, stride_word, kept, listed, entry: mark, twin_entry: twin_mark, buf_copy: None, buf_copy_gen: 0 };
            let result = self.emit_listed(index, &entry, views, twin_clear(), batch, counts);
            views.made.insert(words, entry);
            Some(result)
        })
    }

    /// [`HostHeap::make_listed`] fast path (`VICTORY_LIST_FAST_V2=1`): batches
    /// copies into a stack-allocated [`CopyBatch`] with contiguous-run
    /// coalescing, and caches `(Weak<Shadow>, address, len)` in `ListView` for
    /// placed buffer views (`resource[0] == 1`) validated by
    /// `crate::shadow::shadow_changes()` so `State::tables` avoids redundant
    /// `listed_view`, `note_listed`, `placed_texture`, and `buffer_copy` work.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make_listed_v2(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        slot_kind: Option<victory_shader::native::ResourceType>,
        is_selected: bool,
        list_epoch: u64,
        tested_depth: usize,
        batch: &mut CopyBatch,
        counts: &mut crate::cpu_counts::Table,
    ) -> Option<ListedV2> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            let cast_gen = if crate::resource::alias_cast_on() {
                crate::resource::alias_cast_gen()
            } else {
                0
            };
            if views.recording != recording || views.cast_gen != cast_gen {
                views.recording = recording;
                views.cast_gen = cast_gen;
                views.made.clear();
            }
            let (start, step) = (views.start, views.step);
            debug_assert!(!windows::core::Interface::as_raw(&views.heap).is_null());
            let slot = |i: u32| {
                debug_assert!(i < ListViews::SLOTS);
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step }
            };
            if let Some(made) = views.made.get_mut(&words) {
                self.emit_listed_v2(index, made, slot(made.at), slot(made.at + 1), twin_clear(), batch, counts);
                let resolved_kind = slot_kind.or_else(|| is_selected.then_some(made.listed.kind).flatten());
                let ready_hit = resolved_kind == Some(victory_shader::native::ResourceType::Srv)
                    && made.listed.ready.0 == list_epoch
                    && made.listed.ready.1 == tested_depth;
                let mut placed_buf = None;
                let mut ready_updated_in_place = false;
                if !ready_hit
                    && let Some(kind) = resolved_kind
                    && matches!(&made.view, View::Placed(_, r, _) if r[0] == 1)
                {
                    let cur_gen = crate::shadow::shadow_changes();
                    let cached = if made.buf_copy_gen == cur_gen {
                        made.buf_copy
                            .as_ref()
                            .and_then(|(w, a, l)| w.upgrade().map(|s| (s, *a, *l)))
                    } else {
                        None
                    };
                    let resolved = cached.or_else(|| {
                        let found = buffer_copy(&made.view);
                        made.buf_copy = found.as_ref().map(|(s, a, l)| (std::sync::Arc::downgrade(s), *a, *l));
                        made.buf_copy_gen = cur_gen;
                        found
                    });
                    if let Some(buf) = resolved {
                        if kind == victory_shader::native::ResourceType::Srv {
                            made.listed.ready = (list_epoch, tested_depth, false);
                            ready_updated_in_place = true;
                        }
                        placed_buf = Some(buf);
                    }
                }
                return Some(ListedV2 {
                    listed: made.listed,
                    placed_buf,
                    ready_updated_in_place,
                });
            }
            let (view, _refs) = view_held_at(words[1], words[2])?;
            let at = 2 * views.made.len() as u32;
            // (A constant buffer's bytes are copied for each draw; with
            // `VICTORY_RT_SHADOW_FIX=1`, the host structure of a ray-tracing
            // structure's view may change with a build in the same list,
            // Darner `f3840d7` `descriptor/host.rs:6319`.)
            if at >= ListViews::SLOTS || list_views_skips_view(&view, crate::hwrt::rt_shadow_fix()) {
                return None;
            }
            let twin = twinned(&view);
            let mut twin_written = false;
            let kept = views.with_slots(at, || {
                make_twinned_recorded(&view, views.slot(at), Some(views.slot(at + 1)), &mut twin_written)
            })?;
            let [mark, twin_mark] = made_entries();
            let stride_word = view_stride_word(&view);
            let mut listed = Listed {
                kind: crate::draw::view_kind(&view),
                texture: is_texture_view(&view),
                ready: (0, 0, false),
                tabled: None,
            };
            let resolved_kind = slot_kind.or_else(|| is_selected.then_some(listed.kind).flatten());
            let mut buf_copy = None;
            let mut buf_copy_gen = 0u64;
            let mut placed_buf = None;
            let mut ready_updated_in_place = false;
            if let Some(kind) = resolved_kind
                && matches!(&view, View::Placed(_, r, _) if r[0] == 1)
            {
                let cur_gen = crate::shadow::shadow_changes();
                let found = buffer_copy(&view);
                buf_copy = found.as_ref().map(|(s, a, l)| (std::sync::Arc::downgrade(s), *a, *l));
                buf_copy_gen = cur_gen;
                if let Some(buf) = found {
                    if kind == victory_shader::native::ResourceType::Srv {
                        listed.ready = (list_epoch, tested_depth, false);
                        ready_updated_in_place = true;
                    }
                    placed_buf = Some(buf);
                }
            }
            let entry = ListView {
                view,
                at,
                twin,
                twin_written,
                stride_word,
                kept,
                listed,
                entry: mark,
                twin_entry: twin_mark,
                buf_copy,
                buf_copy_gen,
            };
            self.emit_listed_v2(index, &entry, views.slot(at), views.slot(at + 1), twin_clear(), batch, counts);
            let out_listed = entry.listed;
            views.made.insert(words, entry);
            Some(ListedV2 {
                listed: out_listed,
                placed_buf,
                ready_updated_in_place,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_listed_v2(
        &self,
        index: u32,
        made: &ListView,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        twin_src: D3D12_CPU_DESCRIPTOR_HANDLE,
        clear: bool,
        batch: &mut CopyBatch,
        counts: &mut crate::cpu_counts::Table,
    ) {
        let twins = self.twins.get(index as usize).is_some();
        let mut copies = (made.kept.is_some() && (!made.twin || made.twin_written)).then_some(batch);
        self.copy_from_v2(index, src, made.entry, copies.as_deref_mut(), counts);
        let missing = twins && made.twin && !made.twin_written;
        let prevent = missing && clear;
        if missing && (clear || crate::cpu_counts::enabled()) {
            LIST_TWIN_COPIES[usize::from(prevent)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if made.twin && twins && !prevent {
            if missing && crate::cpu_counts::enabled() {
                counts.unwritten_twins += 1;
            }
            self.copy_from_v2(self.raw + index, twin_src, made.twin_entry, copies, counts);
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.clear_twin(index);
        }
        self.write_stride(index, made.stride_word);
        self.keep_ref(index, made.kept.as_ref());
    }

    fn copy_from_v2(
        &self,
        to: u32,
        from: D3D12_CPU_DESCRIPTOR_HANDLE,
        entry: [u32; 2],
        batch: Option<&mut CopyBatch>,
        counts: &mut crate::cpu_counts::Table,
    ) {
        if let Some(table) = &self.mark_views {
            table.write(to, entry);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(batch) = batch {
            batch.push(self.cpu(to), from, counts);
            return;
        }
        let Some(host) = host() else { return };
        let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        if let Some(start) = start {
            counts.ns += start.elapsed().as_nanos() as u64;
            counts.calls += 1;
            counts.singles += 1;
        }
    }

    fn emit_listed(&self, index: u32, made: &ListView, views: &ListViews, clear: bool,
        batch: Option<&mut TableBatch>, counts: &mut crate::cpu_counts::Table,
    ) -> Listed {
        let twins = self.twins.get(index as usize).is_some();
        // Without a hold or an initialized expected twin, copy the entry immediately.
        let mut copies = batch.filter(|_| made.kept.is_some() && (!made.twin || made.twin_written));
        self.copy_from(index, views.slot(made.at), made.entry, copies.as_deref_mut(), counts);
        let missing = twins && made.twin && !made.twin_written;
        let prevent = missing && clear;
        if missing && (clear || crate::cpu_counts::enabled()) {
            LIST_TWIN_COPIES[usize::from(prevent)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if made.twin && twins && !prevent {
            if missing && crate::cpu_counts::enabled() {
                counts.unwritten_twins += 1;
            }
            self.copy_from(self.raw + index, views.slot(made.at + 1), made.twin_entry, copies, counts);
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.clear_twin(index);
        }
        self.write_stride(index, made.stride_word);
        self.keep_ref(index, made.kept.as_ref());
        made.listed
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    fn copy_from(
        &self,
        to: u32,
        from: D3D12_CPU_DESCRIPTOR_HANDLE,
        entry: [u32; 2],
        batch: Option<&mut TableBatch>,
        counts: &mut crate::cpu_counts::Table,
    ) {
        if let Some(table) = &self.mark_views {
            table.write(to, entry);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(batch) = batch {
            batch.destinations.push(self.cpu(to));
            batch.sources.push(from);
            return;
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        if let Some(start) = start {
            counts.ns += start.elapsed().as_nanos() as u64;
            counts.calls += 1;
            counts.singles += 1;
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
            self.clear_twin(index);
            self.keep(index, None);
            return;
        }
        if tex_pub_batch()
            && staged(false, 0).is_some()
            && let Some(tpl) = templates()
        {
            if self.template_of(index) == TID_NULL_2D {
                TEX_PUB_STATS[2].fetch_add(1, Ordering::Relaxed);
                self.write_stride(index, 0);
                return;
            }
            self.write_template_direct(index, TID_NULL_2D, tpl);
            self.write_stride(index, 0);
            return;
        }
        self.set_template(index, TID_NONE);
        null_view(self.at(index));
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        self.write_stride(index, 0);
        self.clear_twin(index);
        self.keep(index, None);
    }

    fn template_of(&self, index: u32) -> u8 {
        self.template_state
            .get(index as usize)
            .map_or(TID_NONE, |s| s.load(Ordering::Acquire))
    }

    fn set_template(&self, index: u32, tid: u8) {
        if let Some(s) = self.template_state.get(index as usize) {
            s.store(tid, Ordering::Release);
        }
    }

    fn has_kept(&self, index: u32) -> bool {
        self.kept
            .get(index as usize)
            .is_some_and(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Swaps `kept[index]` to `resource`, pushing any replaced resource into
    /// `retired` so the caller can retire a whole batch once locks are dropped.
    fn swap_kept_into(&self, index: u32, resource: Option<ID3D12Resource>, retired: &mut Vec<ID3D12Resource>) {
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        use windows::core::Interface;
        let old = {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            if let Some(identity) = self.dynamic_identity.get(index.wrapping_sub(self.count) as usize) {
                identity.store(resource.as_ref().map_or(0, |r| r.as_raw() as usize), Ordering::Release);
            }
            if let Some(bits) = &self.kept_bits
                && index < self.count
            {
                bits.set_bit(index, resource.is_some());
            }
            std::mem::replace(&mut *slot, resource)
        };
        if let Some(old) = old {
            retired.push(old);
        }
    }

    /// As [`HostHeap::swap_kept_into`], borrowing `resource` so a slot already
    /// holding the same COM object returns without `AddRef`/`Release`.
    fn swap_kept_ref_into(&self, index: u32, resource: Option<&ID3D12Resource>, retired: &mut Vec<ID3D12Resource>) {
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        use windows::core::Interface;
        let old = {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().map(Interface::as_raw) == resource.map(Interface::as_raw) {
                return;
            }
            let old = std::mem::replace(&mut *slot, resource.cloned());
            if let Some(identity) = self.dynamic_identity.get(index.wrapping_sub(self.count) as usize) {
                identity.store(resource.map_or(0, |r| r.as_raw() as usize), Ordering::Release);
            }
            if let Some(bits) = &self.kept_bits
                && index < self.count
            {
                bits.set_bit(index, resource.is_some());
            }
            old
        };
        if let Some(old) = old {
            retired.push(old);
        }
    }

    /// Copies a non-shader-visible descriptor `from` into title slot `index`,
    /// updating `mark_views` and diagnostics timestamps.
    fn copy_direct_slot(&self, index: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE, entry: [u32; 2]) {
        if let Some(table) = &self.mark_views {
            table.write(index, entry);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(index as usize) {
            written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        // SAFETY: `index` is a valid slot of this heap and `from` is a live CPU descriptor.
        unsafe {
            host.device
                .CopyDescriptorsSimple(1, self.cpu(index), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
    }

    /// Writes pre-built template `tid` directly into slot `index`, clears any
    /// twin using `TID_NULL_BUF`, updates `template_state`, and keeps the
    /// template's resource (if any) by reference.
    fn write_template_direct(&self, index: u32, tid: u8, tpl: &TemplateDescriptors) {
        self.copy_direct_slot(index, tpl.handle(tid), victory_shader::emit::MARK_SINK_ENTRY);
        if let Some(made_twin) = self.twins.get(index as usize)
            && made_twin.swap(false, Ordering::Relaxed)
        {
            self.copy_direct_slot(self.raw + index, tpl.handle(TID_NULL_BUF), victory_shader::emit::MARK_SINK_ENTRY);
        }
        self.set_template(index, tid);
        self.keep_ref(index, template_kept(tid, tpl.has_neutral));
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool, entry: [u32; 2]) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index, entry);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index, victory_shader::emit::MARK_SINK_ENTRY);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if let Some(refs) = &self.dynamic_refs
            && let Some(d) = index.checked_sub(self.count)
            && let Some(slot) = self.dynamic_kept.get(d as usize)
        {
            keep_ref_local::keep_dynamic_owned(self.id, refs, slot, resource);
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let old = {
            use windows::core::Interface;
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            // The same again: nothing to retire.
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            if let Some(identity) = self.dynamic_identity.get(index.wrapping_sub(self.count) as usize) {
                identity.store(resource.as_ref().map_or(0, |r| r.as_raw() as usize), std::sync::atomic::Ordering::Release);
            }
            if let Some(bits) = &self.kept_bits
                && index < self.count
            {
                bits.set_bit(index, resource.is_some());
            }
            std::mem::replace(&mut *slot, resource)
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            crate::host::retire_resource(old);
        }
    }

    /// As [`HostHeap::keep`], borrowing `resource` so a slot that already
    /// holds the same COM object returns without cloning (`AddRef`/`Release`).
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        self.keep_ref_into(index, resource, None);
    }

    /// [`HostHeap::keep_ref`], what the slot held before going to `retired`
    /// if given.
    fn keep_ref_into(&self, index: u32, resource: Option<&ID3D12Resource>, retired: Option<&mut Vec<ID3D12Resource>>) {
        if let Some(refs) = &self.dynamic_refs
            && let Some(d) = index.checked_sub(self.count)
            && let Some(slot) = self.dynamic_kept.get(d as usize)
        {
            keep_ref_local::keep_dynamic_ref(self.id, refs, slot, resource, retired);
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        use windows::core::Interface;
        let count = crate::cpu_counts::enabled();
        let identity = self.dynamic_identity.get(index.wrapping_sub(self.count) as usize);
        let raw = resource.map_or(0, |r| r.as_raw() as usize);
        if identity.is_some_and(|id| id.load(std::sync::atomic::Ordering::Acquire) == raw) {
            if count { crate::cpu_counts::kept_wait(None); }
            return;
        }
        let old = {
            let start = count.then(std::time::Instant::now);
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(start) = start { crate::cpu_counts::kept_wait(Some(start.elapsed())); }
            // The same again: nothing to clone or retire.
            if slot.as_ref().map(Interface::as_raw) == resource.map(Interface::as_raw) {
                return;
            }
            let old = std::mem::replace(&mut *slot, resource.cloned());
            if let Some(identity) = identity {
                identity.store(raw, std::sync::atomic::Ordering::Release);
            }
            if let Some(bits) = &self.kept_bits
                && index < self.count
            {
                bits.set_bit(index, resource.is_some());
            }
            old
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            match retired {
                Some(retired) => retired.push(old),
                None => crate::host::retire_resource(old),
            }
        }
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        if self.dynamic_refs.is_some()
            && let Some(d) = index.checked_sub(self.count)
            && let Some(slot) = self.dynamic_kept.get(d as usize)
        {
            return keep_ref_local::clone_slot(slot);
        }
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer. `entry`: its mark
    /// entry (`crate::write_marks::mark_entry`).
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64, entry: [u32; 2]) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index, entry);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes dynamic slot `index` a 2D texture UAV of `texture` at `mip_slice`
    /// in this shader-visible heap (`reflect_fast::clear_u31` / `clamp_u31`
    /// zero-`SetDescriptorHeaps` fast path).
    pub(crate) fn uav_2d_at(
        &self,
        index: u32,
        texture: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
    ) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: mip_slice,
                    PlaneSlice: 0,
                },
            },
        };
        // SAFETY: dynamic slot of our heap and live texture resource.
        unsafe {
            host.device.CreateUnorderedAccessView(
                texture,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep_ref(index, Some(texture));
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        self.constant_at_into(index, buffer, gpu, size, None);
    }

    /// [`HostHeap::constant_at`], the resource the slot showed before going
    /// to `retired` (if given) instead of being retired one by one: the
    /// caller retires them together ([`crate::host::retire_resources`]).
    pub(crate) fn constant_at_into(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        size: u32,
        retired: Option<&mut Vec<ID3D12Resource>>,
    ) {
        self.constant_at_with_gpu(index, buffer, None, gpu, size, retired);
    }

    /// As [`HostHeap::constant_at_into`], reusing caller-cached
    /// `buffer_gpu` (`buffer.GetGPUVirtualAddress()`) when provided so batched
    /// fills skip redundant per-slot COM calls.
    pub(crate) fn constant_at_with_gpu(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: Option<u64>,
        gpu: u64,
        size: u32,
        retired: Option<&mut Vec<ID3D12Resource>>,
    ) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            // SAFETY: a live buffer that holds the range.
            let base = buffer_gpu.unwrap_or_else(|| unsafe { buffer.GetGPUVirtualAddress() });
            let first = (gpu - base) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        self.twin_made(index, twin.is_some(), victory_shader::emit::MARK_SINK_ENTRY);
        self.write_stride(index, 0);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_ref_into(index, holds.then_some(buffer), retired);
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`, with its mark entry (`crate::write_marks::mark_entry`; the
    /// sink's for any but a view of a copy shaders write).
    fn put(&self, index: u32, entry: [u32; 2]) {
        self.copy_to(index, 0, entry);
    }

    /// The raw twin this thread made last goes to that of slot `index`, with
    /// its mark entry.
    fn put_twin(&self, index: u32, entry: [u32; 2]) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1, entry);
        }
    }

    /// The one way a descriptor this thread made (`which`: 0 the view, 1 its
    /// twin) gets to slot `to` of the heap: with its mark entry, also when
    /// it was made in place.
    fn copy_to(&self, to: u32, which: u32, entry: [u32; 2]) {
        if let Some(table) = &self.mark_views {
            table.write(to, entry);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        waiting.push_back((frame, slots));
        self.waiting_ready_frame
            .fetch_min(frame.saturating_add(COPIED_GRACE), Ordering::Release);
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        if crate::heap_marks::indirect_heap_fast()
            && self.waiting_ready_frame.load(Ordering::Acquire) > frame
        {
            return Vec::new();
        }
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        let next_ready = waiting
            .iter()
            .map(|(w, _)| w.saturating_add(COPIED_GRACE))
            .min()
            .unwrap_or(u64::MAX);
        self.waiting_ready_frame.store(next_ready, Ordering::Release);
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<HeldView> {
        self.mirror_inner(index, handle, for_draw, false, None).map(|(v, _)| v)
    }

    /// As [`HostHeap::mirror`], buffering [`TextureQueue`] `WRITE` updates into
    /// `batch` to reduce lock contention across bulk descriptor loops.
    pub(crate) fn mirror_batched(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        batch: &mut QueueBatch,
    ) -> Option<HeldView> {
        self.mirror_inner(index, handle, for_draw, false, Some(batch)).map(|(v, _)| v)
    }

    /// As [`HostHeap::mirror_batched`] for a draw reading slot `index` through a
    /// descriptor table: stamps `tabled` before queueing so a newly-mirrored
    /// texture slot does not enter `TextureQueue` only to be removed lines later.
    /// Returns `(view, already_tabled)` (hand-ported from upstream `5b485d0b4`,
    /// `qlfu`, GPL-3.0-or-later).
    pub(crate) fn mirror_tabled_batched(
        &self,
        index: u32,
        handle: u64,
        batch: &mut QueueBatch,
    ) -> Option<(HeldView, bool)> {
        self.mirror_inner(index, handle, true, true, Some(batch))
    }

    /// As [`HostHeap::mirror_tabled_batched`] for `VICTORY_DESC_SLOT_FAST=1`:
    /// stamps `tabled` before `note_buffer_at` so a newly-mirrored tabled slot
    /// never enters `TextureQueue`, without needing a [`QueueBatch`].
    pub(crate) fn mirror_tabled_fast(&self, index: u32, handle: u64) -> Option<(HeldView, bool)> {
        self.mirror_inner(index, handle, true, true, None)
    }

    fn stamp_tabled_atomic(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        if read {
            stamp.store(now | TABLED_READ, Relaxed);
        } else if stamp.load(Relaxed) & !TABLED_READ != now {
            stamp.store(now, Relaxed);
        }
    }

    /// Refreshes or clears an `R9G9B9E5` alias-cast static slot after
    /// `resource::alias_cast_gen()` advances without silently zeroing `made`
    /// while leaving stale cast SRVs live or breaking `VICTORY_DESC_DEFER_CLEAR=1` (F04).
    fn refresh_or_clear_alias_cast_slot(&self, idx: u32, rekeep: &mut Vec<u32>) {
        let mut refs = ViewRefs::default();
        let _held = self.made.lock(idx);
        let shown = self.made.get(idx).unwrap_or(0);
        if shown == 0 || self.has_pending_clear(idx) {
            // Either already null or already queued in `deferred_clears`:
            // preserve `made` so `drain_deferred_clears` clears the GPU slot cleanly.
            return;
        }
        if let Some(view) = refs.at(shown as u32, (shown >> 32) as u32) {
            LAST_MADE_R9G9B9E5_PLACED.set(false);
            let mut twin_written = false;
            if let Some(kept) = make_twinned_recorded(&view, self.at(idx), self.twin(idx), &mut twin_written) {
                let entries = made_entries();
                self.put(idx, entries[0]);
                self.twin_made(idx, twinned(&view) && (twin_written || !twin_clear()), entries[1]);
                self.set_template(idx, TID_NONE);
                self.keep(idx, kept);
                self.quick_is(idx, shown);
                if LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                    rekeep.push(idx);
                }
                return;
            }
            let _ = LAST_MADE_R9G9B9E5_PLACED.replace(false);
        }
        if !self.sampler && desc_defer_clear() {
            let (started, finished) = crate::host::submissions();
            if started > finished {
                let epoch = self.arm_deferred_clear(idx);
                if epoch != 0 {
                    self.quick_is(idx, 0);
                    self.push_deferred_clear(DeferredClear {
                        after: started,
                        index: idx,
                        handle: 0,
                        expected_key: shown,
                        epoch,
                        stale_unmake: true,
                    });
                    DEFER_CLEAR_STATS[1].fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
        }
        self.unmake(idx, &mut refs);
    }

    fn sync_alias_cast_gen(&self) {
        let cur_gen = crate::resource::alias_cast_gen();
        if self.alias_cast_gen.load(std::sync::atomic::Ordering::Acquire) == cur_gen {
            return;
        }
        let slots = {
            let mut list = self.alias_cast_slots.lock().unwrap_or_else(|e| e.into_inner());
            if self.alias_cast_gen.load(std::sync::atomic::Ordering::Acquire) == cur_gen {
                return;
            }
            self.alias_cast_gen.store(cur_gen, std::sync::atomic::Ordering::Release);
            std::mem::take(&mut *list)
        };
        let mut rekeep = Vec::new();
        for idx in slots {
            self.refresh_or_clear_alias_cast_slot(idx, &mut rekeep);
        }
        if !rekeep.is_empty() {
            let mut list = self.alias_cast_slots.lock().unwrap_or_else(|e| e.into_inner());
            for idx in rekeep {
                if !list.contains(&idx) {
                    list.push(idx);
                }
            }
        }
    }

    fn record_alias_cast_slot(&self, index: u32, observed_gen: u64) {
        if self.sampler || index >= self.count {
            return;
        }
        {
            let mut list = self.alias_cast_slots.lock().unwrap_or_else(|e| e.into_inner());
            if !list.contains(&index) {
                list.push(index);
            }
        }
        // Close the race where `alias_cast_gen` advanced while this slot was
        // being mirrored concurrently: refresh or clear immediately if stale.
        if crate::resource::alias_cast_gen() != observed_gen {
            let mut rekeep = Vec::new();
            self.refresh_or_clear_alias_cast_slot(index, &mut rekeep);
            if !rekeep.is_empty() {
                let mut list = self.alias_cast_slots.lock().unwrap_or_else(|e| e.into_inner());
                for idx in rekeep {
                    if !list.contains(&idx) {
                        list.push(idx);
                    }
                }
            }
        }
    }

    fn mirror_inner(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        tabled_read: bool,
        batch: Option<&mut QueueBatch>,
    ) -> Option<(HeldView, bool)> {
        if !self.sampler && crate::resource::alias_cast_on() {
            self.sync_alias_cast_gen();
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_held_at(i, generation)
        {
            return Some((view, false));
        }
        // A final release can enter descriptor::forget, including on early returns.
        let mut refs = ViewRefs::default();
        let mut old_refs = ViewRefs::default();
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| refs.at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                let (started, finished) = if !self.sampler && desc_defer_clear() {
                    crate::host::submissions()
                } else {
                    (0, 0)
                };
                if !self.sampler && desc_defer_clear() && started > finished {
                    if !self.has_pending_clear(index) {
                        let epoch = self.arm_deferred_clear(index);
                        self.quick_is(index, 0);
                        if crate::hwrt::rt_shadow_fix() {
                            self.note_tlas_slot(index, None);
                        }
                        let _ = self.note_buffer_inner(index, None, false, batch);
                        if epoch != 0 {
                            self.push_deferred_clear(DeferredClear {
                                after: started,
                                index,
                                handle,
                                expected_key: shown,
                                epoch,
                                stale_unmake: false,
                            });
                            DEFER_CLEAR_STATS[0].fetch_add(1, Ordering::Relaxed);
                        } else {
                            self.made.set(index, 0);
                            self.make_null(index);
                        }
                    }
                } else {
                    self.cancel_deferred_clear(index);
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    self.make_null(index);
                    if crate::hwrt::rt_shadow_fix() {
                        self.note_tlas_slot(index, None);
                    }
                    let _ = self.note_buffer_inner(index, None, false, batch);
                }
            } else if for_draw || ((tex_skip() || self.desc_fast) && self.queued(index) != Some(false)) {
                // Left for later and stale since (or still queued when cleared): out of the sets and the stride table.
                let _ = self.note_buffer_inner(index, None, false, batch);
            }
            return None;
        };
        let was_pending_clear = self.cancel_deferred_clear(index);
        let mut already_tabled = false;
        if shown == key {
            if was_pending_clear {
                // Same-record rewrite (`K1 -> clear -> K1`) while the deferred clear
                // was in flight: the live GPU descriptor is still `K1`, so restore
                // stripped slot metadata (`quick`, `tlas_slots`, `buffers`, `placed`,
                // `TextureQueue`) now that `clear_epoch` cancelled the pending clear.
                let frame = crate::frame::current();
                if tabled_read && !self.sampler {
                    self.stamp_tabled_atomic(index, is_texture_view(&view), frame);
                    already_tabled = true;
                }
                let stale = self.note_buffer_at(index, Some(&view), for_draw, frame, batch);
                self.note_tlas_slot(index, tlas_view_va(&view));
                self.quick_is(index, key);
                drop(held);
                self.unmake_stale(index, stale);
            }
        } else {
            let frame = crate::frame::current();
            if tabled_read && !self.sampler {
                self.stamp_tabled_atomic(index, is_texture_view(&view), frame);
                already_tabled = true;
            }
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer_at(index, Some(&view), for_draw, frame, batch);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = old_refs.at(shown as u32, (shown >> 32) as u32)
            {
                let kin = if keep_shown_safe() { kin_safe(&old, &view) } else { kin(&old, &view) };
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(((view, refs), already_tabled));
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kept_meanwhile(&old, &view);
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(((view, refs), already_tabled));
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(((view, refs), already_tabled));
                }
                let old = old_refs.at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| kept_meanwhile(&old, &view));
                // When `VICTORY_DESC_DEFER_CLEAR=1` is active and prior GPU
                // submissions are still in flight (`started > finished`), never
                // clobber a live slot (`shown != 0`) with `neutral_for(&view)`
                // while those lists `<= after` are still sampling `old`.
                let keep_live_in_flight =
                    shown != 0 && desc_defer_clear() && {
                        let (started, finished) = crate::host::submissions();
                        started > finished
                    };
                if shown == 0 || (!kept && !keep_live_in_flight) {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    if tex_pub_batch()
                        && staged(false, 0).is_some()
                        && let Some(tpl) = templates()
                    {
                        let tid = neutral_template_id(&view);
                        if shown == 0 && self.template_of(index) == tid {
                            TEX_PUB_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        } else {
                            self.quick_is(index, 0);
                            self.made.set(index, 0);
                            self.write_template_direct(index, tid, tpl);
                        }
                    } else {
                        self.quick_is(index, 0);
                        self.made.set(index, 0);
                        self.set_template(index, TID_NONE);
                        let kept = neutral_for(&view, self.at(index));
                        self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
                        self.clear_twin(index);
                        self.keep(index, kept);
                        if crate::hwrt::rt_shadow_fix() {
                            self.note_tlas_slot(index, None);
                        }
                    }
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(((view, refs), already_tabled));
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            if tex_pub_batch() && !self.sampler && staged(false, 0).is_some() {
                if later {
                    if let Some(tpl) = templates() {
                        let tid = neutral_template_id(&view);
                        if shown == 0 && self.template_of(index) == tid {
                            TEX_PUB_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        } else {
                            self.quick_is(index, 0);
                            self.made.set(index, 0);
                            self.write_template_direct(index, tid, tpl);
                        }
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(((view, refs), already_tabled));
                    }
                } else if !twinned(&view) {
                    let track_alias = crate::resource::alias_cast_on();
                    let alias_gen_before = if track_alias {
                        LAST_MADE_R9G9B9E5_PLACED.set(false);
                        crate::resource::alias_cast_gen()
                    } else {
                        0
                    };
                    let cached_tex = match &view {
                        View::Placed(false, resource, _) if resource[0] != 1 => {
                            placed_texture_cached(&view).and_then(|resolved| match resolved {
                                View::Shader(r, desc) => with_srv_cache(|cache| {
                                    cache.begin_batch();
                                    cache.get_or_make_texture_srv(r as crate::object::This, desc.as_ref())
                                })
                                .flatten(),
                                _ => None,
                            })
                        }
                        View::Shader(r, desc) => with_srv_cache(|cache| {
                            cache.begin_batch();
                            cache.get_or_make_texture_srv(*r as crate::object::This, desc.as_ref())
                        })
                        .flatten(),
                        _ => None,
                    };
                    if let Some((src, tex)) = cached_tex {
                        self.quick_is(index, 0);
                        self.made.set(index, key);
                        self.set_template(index, TID_NONE);
                        self.copy_direct_slot(index, src, victory_shader::emit::MARK_SINK_ENTRY);
                        if let Some(made_twin) = self.twins.get(index as usize)
                            && made_twin.swap(false, std::sync::atomic::Ordering::Relaxed)
                        {
                            if let Some(tpl) = templates() {
                                self.copy_direct_slot(
                                    self.raw + index,
                                    tpl.handle(TID_NULL_BUF),
                                    victory_shader::emit::MARK_SINK_ENTRY,
                                );
                            } else {
                                null_buffer_view(self.at(self.raw + index));
                                self.put(self.raw + index, victory_shader::emit::MARK_SINK_ENTRY);
                            }
                        }
                        self.keep_ref(index, Some(&tex));
                        if crate::hwrt::rt_shadow_fix() {
                            self.note_tlas_slot(index, None);
                        }
                        self.quick_is(index, key);
                        drop(held);
                        if track_alias && LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                            self.record_alias_cast_slot(index, alias_gen_before);
                        }
                        self.unmake_stale(index, stale);
                        return Some(((view, refs), already_tabled));
                    }
                }
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            self.set_template(index, TID_NONE);
            let track_alias = !later && !self.sampler && crate::resource::alias_cast_on();
            let alias_gen_before = if track_alias {
                LAST_MADE_R9G9B9E5_PLACED.set(false);
                crate::resource::alias_cast_gen()
            } else {
                0
            };
            let mut twin_written = false;
            let (kept, entries) = if later {
                (None, [victory_shader::emit::MARK_SINK_ENTRY; 2])
            } else {
                (make_twinned_recorded(&view, self.at(index), self.twin(index), &mut twin_written), made_entries())
            };
            let stand_in = if kept.is_none() && !self.sampler {
                if tex_pub_batch()
                    && staged(false, 0).is_some()
                    && let Some(tpl) = templates()
                {
                    let tid = neutral_template_id(&view);
                    self.copy_direct_slot(index, tpl.handle(tid), victory_shader::emit::MARK_SINK_ENTRY);
                    self.clear_twin(index);
                    if later {
                        self.set_template(index, tid);
                    }
                    self.keep_ref(index, template_kept(tid, tpl.has_neutral));
                    self.note_tlas_slot(index, None);
                    self.quick_is(index, if later { 0 } else { key });
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(((view, refs), already_tabled));
                }
                neutral_for(&view, self.at(index))
            } else {
                None
            };
            if kept.is_some() || !self.sampler {
                self.put(index, entries[0]);
            }
            self.twin_made(index, kept.is_some() && twinned(&view) && (twin_written || !twin_clear()), entries[1]);
            self.keep(index, kept.flatten().or(stand_in));
            self.note_tlas_slot(index, if later { None } else { tlas_view_va(&view) });
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            if track_alias && LAST_MADE_R9G9B9E5_PLACED.replace(false) {
                self.record_alias_cast_slot(index, alias_gen_before);
            }
            self.unmake_stale(index, stale);
        }
        Some(((view, refs), already_tabled))
    }

    /// Notes (or forgets) a slot holding a ray-tracing structure's view, for
    /// [`HostHeap::refresh_tlas`]. Only with hardware ray tracing.
    fn note_tlas_slot(&self, index: u32, console_va: Option<u64>) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if let Some(va) = console_va.filter(|_| crate::hwrt::active()) {
            let mut slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.insert(index, va);
            self.has_tlas_slots.store(true, Release);
        } else if self.has_tlas_slots.load(Acquire) {
            let mut slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.remove(&index);
            if slots.is_empty() {
                self.has_tlas_slots.store(false, Release);
            }
        }
    }

    /// Points every slot viewing console TLAS `console_va` at host TLAS `host_va`.
    pub(crate) fn refresh_tlas(&self, console_va: u64, host_va: u64, kept: &ID3D12Resource) {
        if self.sampler || !self.has_tlas_slots.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let matching: Vec<u32> = {
            let slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().filter_map(|(&idx, &va)| (va == console_va).then_some(idx)).collect()
        };
        if matching.is_empty() {
            return;
        }
        let Some(host) = host() else { return };
        let desc = tlas_srv(host_va);
        for index in matching {
            let _held = self.made.lock(index);
            let still = {
                let slots = self.tlas_slots.lock().unwrap_or_else(|e| e.into_inner());
                slots.get(&index) == Some(&console_va)
            };
            if !still {
                continue;
            }
            // SAFETY: a slot of this heap and a live host structure.
            unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), self.at(index)) };
            self.put(index, victory_shader::emit::MARK_SINK_ENTRY);
            self.keep(index, Some(kept.clone()));
        }
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Whether slot `index` already shows the live view `(i, generation)` and
    /// [`HostHeap::mirror`] would take its quick-return path without mutating
    /// any slot state (`VICTORY_HEAP_SYNC_TRIM=1`).
    pub(crate) fn quick_shows_live(&self, index: u32, i: u32, generation: u32) -> bool {
        if !self.sampler && crate::resource::alias_cast_on() {
            self.sync_alias_cast_gen();
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        quick_mirror()
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && super::view_live_at(i, generation)
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics and tests).
    #[cfg(any(feature = "diagnostics", test))]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        use windows::core::Interface;
        Some(self.raw_in(index)? == buffer.as_raw() as usize)
    }

    fn raw_in(&self, index: u32) -> Option<usize> {
        if self.dynamic_refs.is_some()
            && let Some(d) = index.checked_sub(self.count)
            && let Some(slot) = self.dynamic_kept.get(d as usize)
        {
            let raw = keep_ref_local::load_raw(slot);
            return (raw != 0).then_some(raw);
        }
        use windows::core::Interface;
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        Some(kept.as_ref()?.as_raw() as usize)
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        if self.desc_fast {
            self.queue_drained(super::queue_site::OTHER).slot_state(index, frame)
        } else if queue_snapshot_active() {
            self.queue_read(super::queue_site::OTHER).slot_state(index, frame)
        } else {
            self.queue(super::queue_site::OTHER).slot_state(index, frame)
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let (view, _refs) = view_held_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// Whether [`ListViews`] must not cache `view` across a command list.
/// Constant buffers copy per-draw bytes; under `VICTORY_RT_SHADOW_FIX=1`,
/// TLAS SRVs are also excluded so a TLAS build/resize in the same command
/// list is never shadowed by a cached stale/empty TLAS descriptor (Darner
/// `f3840d7` `descriptor/host.rs:6319`).
fn list_views_skips_view(view: &View, rt_shadow_fix: bool) -> bool {
    matches!(view, View::Constant(..)) || (rt_shadow_fix && tlas_view_va(view).is_some())
}

/// The console structure's address in a ray-tracing structure's view (an
/// SRV of no resource whose description holds it), or none for any other view.
fn tlas_view_va(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32).filter(|&va| va != 0)
        }
        _ => None,
    }
}

/// A view of the host structure at `host_va`.
fn tlas_srv(host_va: u64) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: host_va,
            },
        },
    }
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Aligned raw window and byte adjustment for a dword-aligned instance list.
fn raw_window_below(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32, u32)> {
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let by = (start % 16) as u32;
    let bytes = count.checked_mul(stride)?;
    if by == 0 || !by.is_multiple_of(4) || bytes == 0 || !bytes.is_multiple_of(4) {
        return None;
    }
    Some(((start & !15) / 4, bytes.checked_add(by)? / 4, by))
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64, uav: bool) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            let required = if uav {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            buffer_format_support(format).0 & required.0 == required.0
        })
}

/// Typed buffer views need the device's format support as well as a legal
/// byte range. In particular, sRGB and depth formats have an element size
/// but no buffer support; some buffer formats support SRVs but not UAVs.
fn buffer_format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    // All formats whose size `resource::element` knows fit here. Each is
    // queried once for the process's host device, with no lock afterwards.
    static FORMATS: [std::sync::OnceLock<D3D12_FORMAT_SUPPORT1>; 256] =
        [const { std::sync::OnceLock::new() }; 256];
    let Some(slot) = FORMATS.get(format.0 as usize) else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    *slot.get_or_init(|| {
        let Some(host) = host() else {
            return D3D12_FORMAT_SUPPORT1_NONE;
        };
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: a plain query into our own structure.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if asked.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    })
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn list_twins_setting(setting: Option<&str>, amd: bool) -> bool {
    match setting {
        Some("0") => false,
        Some("1") => true,
        _ => amd,
    }
}

fn list_twins_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let amd = host().is_some_and(|h| crate::indirect::amd(&h.device));
        list_twins_setting(std::env::var("VICTORY_LIST_TWINS_MOVED").ok().as_deref(), amd)
    })
}

fn listed_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE, which: usize) -> bool {
    at.ptr != 0 && LISTED_SLOTS.get()[which] == at.ptr
}

fn primary_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_PRIMARY_MOVED").is_some_and(|v| v == "1"))
}

pub(crate) static LIST_PRIMARY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Only CPU-private descriptors may be patched. Count moves in list slots
/// separately from moves in the staged twin slot.
fn move_twin(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32, lists: bool) -> bool {
    if staged(false, 1).is_some_and(|s| s.ptr == at.ptr) {
        return move_raw(at, start, bytes, by);
    }
    if lists && listed_slot(at, 1) && move_raw(at, start, bytes, by) {
        LIST_TWINS_MOVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

pub(crate) static LIST_TWINS_MOVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn raw_buffer_srv(first: u64, count: u32) -> D3D12_BUFFER_SRV {
    D3D12_BUFFER_SRV {
        FirstElement: first,
        NumElements: count,
        StructureByteStride: 0,
        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
    }
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let mut window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    // Ported from Ancient-Souzou/Whiplash-Contribution at 042f120 (Souzou).
    let mut shift = 0;
    if window.is_none() && desc.Format == DXGI_FORMAT_UNKNOWN && primary_enabled()
        && let Some((first, count, by)) = raw_window_below(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride)
        && (listed_slot(at, 0) || staged(false, 0).is_some_and(|s| s.ptr == at.ptr))
        && buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, shadow.width(), false)
    {
        let mut padded = desc;
        padded.Format = DXGI_FORMAT_R32_TYPELESS;
        padded.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        padded.Anonymous.Buffer = raw_buffer_srv(first, count);
        let host = host()?;
        // SAFETY: a checked window into a live resource and a CPU-private slot.
        let start = unsafe {
            host.device.CreateShaderResourceView(&shadow.buffer, Some(&padded), at);
            shadow.buffer.GetGPUVirtualAddress() + first * 4
        };
        if move_raw(at, start, count * 4, by) {
            shift = by;
            window = Some((first, count));
            LIST_PRIMARY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            LIST_PRIMARY[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Discard the temporary view even if the structured fallback is refused.
            null_buffer_view(at);
        }
    }
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = raw_buffer_srv(first, count);
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, false) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    if shift == 0 {
        // SAFETY: a live buffer and a slot of our heap.
        unsafe { host.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), at) };
    }
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            // A moved primary describes the padded window here. The twin
            // must skip its prefix too, under the twin switch's own policy.
            if shift != 0 {
                TWINS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let by = by + shift;
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = raw_buffer_srv(first, count);
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !move_twin(twin, start, count.saturating_mul(4), by, list_twins_enabled()) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, true) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    // Write marks: byte 0 of the view as made, and the bytes of the title's
    // element (raw: 1).
    // SAFETY: a live buffer.
    let buffer_gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() };
    let marks = shadow.mark_base().is_some();
    let mut entries = [victory_shader::emit::MARK_SINK_ENTRY; 2];
    if marks {
        let (made, unit) = if window.is_some() { (4, element) } else { (element, if raw { 1 } else { element }) };
        entries[0] = crate::write_marks::mark_entry(Some(&*shadow), buffer_gpu + first * made, unit as u32);
    }
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !move_twin(twin, start, count.saturating_mul(4), by, list_twins_enabled()) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            } else if marks {
                // Raw, from where the view begins (moved there).
                entries[1] = crate::write_marks::mark_entry(Some(&*shadow), start + u64::from(by), 1);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    MADE_ENTRIES.set(entries);
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        crate::resource::note_cast(
            if unordered { "unordered access" } else { "shader resource" },
            own,
            view,
        );
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

thread_local! {
    /// The mark entries of the descriptors [`make_twinned`] made last on
    /// this thread: the view's and its twin's ([`made_entries`]).
    static MADE_ENTRIES: std::cell::Cell<[[u32; 2]; 2]> =
        const { std::cell::Cell::new([victory_shader::emit::MARK_SINK_ENTRY; 2]) };
}

/// The mark entries (`crate::write_marks::mark_entry`) of the view and of
/// its raw twin [`make_twinned`] made last on this thread, from their final
/// descriptors: the sink's but for an unordered access view of a copy with
/// marks (and its twin, if one was made and moved where it begins).
fn made_entries() -> [[u32; 2]; 2] {
    MADE_ENTRIES.get()
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    make_twinned_recorded(view, at, twin, &mut false)
}

/// Resolves the final host SRV descriptor for a host texture `copy` and raw
/// title view words `desc` (format fit, tiled `first_shown`, `copy.base` /
/// `pressure_copy`). Returns `None` if `fits()` refuses the format/flags.
fn resolve_texture_srv_desc(
    #[allow(unused_variables)] resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc: Option<&[u32; 10]>,
    first_shown: u32,
    pressure_copy: bool,
) -> Option<Option<D3D12_SHADER_RESOURCE_VIEW_DESC>> {
    let texture = &copy.texture;
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: a live resource.
        let own = unsafe { texture.GetDesc() }.Format.0;
        if matches!(own, 19..=22 | 44..=47) {
            static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(&(own, desc.copied())) {
                seen.push((own, desc.copied()));
                tracing::info!(
                    ?resource,
                    texture_format = own,
                    view = ?desc,
                    "shader view of a depth-stencil texture"
                );
            }
        }
    }
    let mut desc = desc.map(srv_desc);
    if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
        return None;
    }
    if first_shown > 0 {
        // SAFETY: a live resource.
        let own = unsafe { texture.GetDesc() };
        let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: own.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        crate::tiles::show_from(desc.get_or_insert(whole), first_shown, u32::from(own.MipLevels));
    }
    if copy.base > 0
        && let Some(desc) = &mut desc
    {
        if pressure_copy {
            // SAFETY: a plain query of a live texture.
            let levels = u32::from(unsafe { texture.GetDesc() }.MipLevels);
            from_pressure_base(desc, copy.base, levels);
        } else {
            from_base(desc, copy.base);
        }
    }
    Some(desc)
}

thread_local! {
    /// Whether `make_twinned_recorded` may create a relaxed-cast `R9G9B9E5_SHAREDEXP`
    /// SRV directly on an `R32_UINT` alias source (`VICTORY_ALIAS_CAST=1`).
    /// Set to `false` by `draw::State::tables` for a draw that writes that same
    /// source texture as a UAV or RTV in the same draw/dispatch.
    static ALLOW_ALIAS_CAST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Set when `make_twinned_recorded` or `TextureSrvCache` mirrors an
    /// `R9G9B9E5` placed texture so `HostHeap::mirror_inner` can track its static
    /// slot for `alias_cast_gen` invalidation without extra lookups.
    static LAST_MADE_R9G9B9E5_PLACED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Key for the persistent relaxed-cast `R9G9B9E5_SHAREDEXP` SRV cache.
/// Keyed by strictly monotonic `HostTexture::serial` + raw title view words:
/// holds zero strong `ID3D12Resource` references (zero VRAM retention) and
/// automatically invalidates whenever a source texture is evicted or recreated.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AliasCastKey {
    pub(crate) src_serial: u64,
    pub(crate) desc: Option<[u32; 10]>,
}

/// Persistent non-shader-visible CPU descriptor cache for relaxed-cast
/// `R32_UINT -> R9G9B9E5_SHAREDEXP` SRVs.
///
/// Append-only up to `SLOTS` (4,096 immutable CPU descriptors): once created,
/// every cached handle may be copied concurrently from any thread via
/// `ID3D12Device::CopyDescriptorsSimple` with zero locks.
pub(crate) struct AliasCastSrvCache {
    device_raw: usize,
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    used: u32,
    cap: u32,
    map: std::collections::HashMap<AliasCastKey, usize>,
    creates: u64,
    hits: u64,
}

// SAFETY: non-shader-visible CPU descriptor heap synchronized by `ALIAS_CAST_GLOBAL`;
// once populated, slots are immutable and safe to copy from concurrently.
unsafe impl Send for AliasCastSrvCache {}

impl AliasCastSrvCache {
    const GLOBAL_SLOTS: u32 = 4096;

    pub(crate) fn new(device: &ID3D12Device, cap: u32) -> Option<Self> {
        let cap = cap.max(1);
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: cap,
                    ..Default::default()
                })
                .ok()?
        };
        // SAFETY: live heap and device queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        Some(Self {
            device_raw: windows::core::Interface::as_raw(device) as usize,
            _heap: heap,
            start,
            step,
            used: 0,
            cap,
            map: std::collections::HashMap::with_capacity(128),
            creates: 0,
            hits: 0,
        })
    }

    /// Returns `(cpu_handle, created_new)` or `None` if `desc` is incompatible
    /// or the immutable slab is full (`used == cap`).
    pub(crate) fn get_or_create(
        &mut self,
        device: &ID3D12Device,
        key: AliasCastKey,
        src_tex: &ID3D12Resource,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, bool)> {
        if let Some(&ptr) = self.map.get(&key) {
            self.hits += 1;
            return Some((D3D12_CPU_DESCRIPTOR_HANDLE { ptr }, false));
        }
        if self.used >= self.cap {
            return None;
        }
        let cast_desc = build_alias_cast_srv_desc(src_tex, key.desc.as_ref())?;
        let slot = self.used;
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        };
        // SAFETY: `src_tex` was created castable with `R9G9B9E5_SHAREDEXP`;
        // `handle` is an exclusive slot in this non-shader-visible CPU heap.
        unsafe {
            device.CreateShaderResourceView(src_tex, Some(&cast_desc), handle);
        }
        self.used += 1;
        self.creates += 1;
        self.map.insert(key, handle.ptr);
        Some((handle, true))
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, u32) {
        (self.creates, self.hits, self.used)
    }
}

/// Thread-private ring overflow cache used only if the 4,096-slot global
/// immutable slab ever fills in a very long session.
struct AliasCastOverflowRing {
    device_raw: usize,
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    ring_keys: Vec<Option<AliasCastKey>>,
    map: std::collections::HashMap<AliasCastKey, u32>,
    next: usize,
}

impl AliasCastOverflowRing {
    const SLOTS: usize = 512;

    fn new(device: &ID3D12Device) -> Option<Self> {
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS as u32,
                    ..Default::default()
                })
                .ok()?
        };
        // SAFETY: live heap and device queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        Some(Self {
            device_raw: windows::core::Interface::as_raw(device) as usize,
            _heap: heap,
            start,
            step,
            ring_keys: vec![None; Self::SLOTS],
            map: std::collections::HashMap::with_capacity(128),
            next: 0,
        })
    }

    fn get_or_create(
        &mut self,
        device: &ID3D12Device,
        key: AliasCastKey,
        src_tex: &ID3D12Resource,
    ) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, bool)> {
        if let Some(&slot) = self.map.get(&key) {
            return Some((
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: self.start + slot as usize * self.step,
                },
                false,
            ));
        }
        let cast_desc = build_alias_cast_srv_desc(src_tex, key.desc.as_ref())?;
        let slot = self.next;
        self.next = (self.next + 1) % Self::SLOTS;
        if let Some(old) = self.ring_keys[slot].take() {
            self.map.remove(&old);
        }
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot * self.step,
        };
        // SAFETY: thread-private non-shader-visible CPU heap slot.
        unsafe {
            device.CreateShaderResourceView(src_tex, Some(&cast_desc), handle);
        }
        self.ring_keys[slot] = Some(key);
        self.map.insert(key, slot as u32);
        Some((handle, true))
    }
}

struct AliasCastTls {
    device_raw: usize,
    l1: std::collections::HashMap<AliasCastKey, usize>,
    overflow: Option<AliasCastOverflowRing>,
}

impl Default for AliasCastTls {
    fn default() -> Self {
        Self {
            device_raw: 0,
            l1: std::collections::HashMap::with_capacity(128),
            overflow: None,
        }
    }
}

static ALIAS_CAST_GLOBAL: Mutex<Option<AliasCastSrvCache>> = Mutex::new(None);

thread_local! {
    static ALIAS_CAST_TLS: std::cell::RefCell<AliasCastTls> = std::cell::RefCell::new(AliasCastTls::default());
}

/// Lock-free (L1 hit) persistent lookup for a relaxed-cast `R9G9B9E5_SHAREDEXP`
/// SRV on `src_tex` (`src_serial`, `desc`). Creates the SRV at most ONCE per
/// `(src_serial, desc)` across all threads in steady state.
pub(crate) fn get_or_make_alias_cast_srv(
    device: &ID3D12Device,
    src_serial: u64,
    src_tex: &ID3D12Resource,
    desc: Option<&[u32; 10]>,
) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    let dev_raw = windows::core::Interface::as_raw(device) as usize;
    let key = AliasCastKey {
        src_serial,
        desc: desc.copied(),
    };
    let l1_hit = ALIAS_CAST_TLS
        .try_with(|cell| {
            let tls = cell.borrow();
            (tls.device_raw == dev_raw)
                .then(|| tls.l1.get(&key).copied())
                .flatten()
        })
        .ok()
        .flatten();
    if let Some(ptr) = l1_hit {
        crate::texture::note_alias_cast_cache_hit();
        return Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr });
    }
    let global_res = {
        let mut guard = ALIAS_CAST_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|g| g.device_raw != dev_raw) {
            *guard = AliasCastSrvCache::new(device, AliasCastSrvCache::GLOBAL_SLOTS);
        }
        guard
            .as_mut()
            .and_then(|g| g.get_or_create(device, key, src_tex))
    };
    if let Some((handle, created)) = global_res {
        if created {
            crate::texture::note_alias_cast_srv();
        } else {
            crate::texture::note_alias_cast_cache_hit();
        }
        let _ = ALIAS_CAST_TLS.try_with(|cell| {
            let mut tls = cell.borrow_mut();
            if tls.device_raw != dev_raw {
                tls.device_raw = dev_raw;
                tls.l1.clear();
                tls.overflow = None;
            }
            if tls.l1.len() >= AliasCastSrvCache::GLOBAL_SLOTS as usize {
                tls.l1.clear();
            }
            tls.l1.insert(key, handle.ptr);
        });
        return Some(handle);
    }
    // Either `desc` was rejected by `build_alias_cast_srv_desc`, or the 4096-slot
    // global slab filled; use thread-private overflow ring for valid descs.
    build_alias_cast_srv_desc(src_tex, desc)?;
    let overflow_res = ALIAS_CAST_TLS
        .try_with(|cell| {
            let mut tls = cell.borrow_mut();
            if tls.device_raw != dev_raw {
                tls.device_raw = dev_raw;
                tls.l1.clear();
                tls.overflow = None;
            }
            if tls.overflow.as_ref().is_none_or(|o| o.device_raw != dev_raw) {
                tls.overflow = AliasCastOverflowRing::new(device);
            }
            tls.overflow
                .as_mut()
                .and_then(|o| o.get_or_create(device, key, src_tex))
        })
        .ok()
        .flatten()?;
    let (handle, created) = overflow_res;
    if created {
        crate::texture::note_alias_cast_srv();
    } else {
        crate::texture::note_alias_cast_cache_hit();
    }
    Some(handle)
}

#[cfg(test)]
pub(crate) fn reset_alias_cast_cache_for_test() {
    *ALIAS_CAST_GLOBAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let _ = ALIAS_CAST_TLS.try_with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.device_raw = 0;
        tls.l1.clear();
        tls.overflow = None;
    });
}

/// Runs `f` with relaxed alias casting allowed (`allow = true`) or temporarily
/// forced off (`allow = false`, same-draw writer conflict fallback).
pub(crate) fn with_alias_cast_allowed<R>(allow: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            ALLOW_ALIAS_CAST.with(|c| c.set(self.0));
        }
    }
    let prev = ALLOW_ALIAS_CAST.with(|c| c.replace(allow));
    let _guard = Guard(prev);
    f()
}

/// Builds a `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` SRV description for a relaxed-cast
/// `R32_UINT` source texture `src_tex` from optional raw title view words `desc`.
/// Returns `None` if `desc` asks for a format other than `R9G9B9E5_SHAREDEXP`
/// (or `UNKNOWN`) or an unsupported dimension.
pub(crate) fn build_alias_cast_srv_desc(
    src_tex: &ID3D12Resource,
    desc: Option<&[u32; 10]>,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if let Some(words) = desc {
        let mut d = srv_desc(words);
        if d.Format.0 == 0 {
            d.Format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        }
        if d.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP {
            return None;
        }
        return Some(d);
    }
    // SAFETY: live host resource.
    let own = unsafe { src_tex.GetDesc() };
    let (view_dim, anon) = match own.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if own.DepthOrArraySize > 1 => (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    FirstArraySlice: 0,
                    ArraySize: u32::from(own.DepthOrArraySize),
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if own.DepthOrArraySize > 1 => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    FirstArraySlice: 0,
                    ArraySize: u32::from(own.DepthOrArraySize),
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        _ => return None,
    };
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: view_dim,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: anon,
    })
}

fn make_twinned_recorded(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    twin_written: &mut bool,
) -> Option<Kept> {
    MADE_ENTRIES.set([victory_shader::emit::MARK_SINK_ENTRY; 2]);
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            // With `VICTORY_NULL_CBV=1` a view at address 0 is the null view
            // `crate::descriptor::create_cbv` records: the caller writes
            // `null_for`. Without this `shadow::find` makes a window of
            // title memory at 0 for it (no buffer is there, so it goes to
            // the loose windows, which make one for any address).
            if address == 0 && crate::asked_for!("VICTORY_NULL_CBV") {
                return None;
            }
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                    *twin_written = true;
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            // Hardware ray tracing (`VICTORY_HW_RT=1`): a ray-tracing structure's
            // descriptor holds its console address in `desc`; make a host SRV of
            // the host TLAS built for it (or the empty TLAS until then).
            if let Some(console_va) = tlas_view_va(view)
                && crate::hwrt::active()
            {
                let (host_va, kept) = crate::hwrt::tlas_for_descriptor(console_va)?;
                // SAFETY: a slot of our heap and a live host structure.
                unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&tlas_srv(host_va)), at) };
                return Some(Some(kept));
            }
            let resource = *resource as crate::object::This;
            let allow_cast = ALLOW_ALIAS_CAST.with(|c| c.get());
            if crate::resource::alias_cast_on() {
                if crate::resource::is_r9g9b9e5_placed(resource) {
                    LAST_MADE_R9G9B9E5_PLACED.set(true);
                }
                if allow_cast
                    && let Some((held_src, src_copy)) = crate::resource::alias_cast_source(resource)
                    && let Some(cached) = get_or_make_alias_cast_srv(
                        device,
                        src_copy.serial,
                        &src_copy.texture,
                        desc.as_ref(),
                    )
                {
                    // SAFETY: `cached` is a live non-shader-visible CPU cast SRV
                    // for `src_copy.texture`; `at` is a live slot in our heap.
                    unsafe {
                        device.CopyDescriptorsSimple(
                            1,
                            at,
                            cached,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                    crate::resource::note_alias_cast_bound(resource, held_src.get());
                    return Some(Some(src_copy.texture.clone()));
                }
                if allow_cast {
                    crate::resource::note_alias_cast_bound(resource, std::ptr::null_mut());
                }
            }
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                // With `VICTORY_PARTLY_CLAMP=1`, a placed texture not all
                // mapped yet is also shown from its first whole level
                // (`crate::resource::show_whole_from`).
                let first = crate::resource::first_shown(resource).unwrap_or(0).max(
                    if crate::resource::partly_clamp() {
                        crate::resource::shown_whole_from(resource)
                    } else {
                        0
                    },
                );
                if first > 0 {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    // (In the title's levels: a host copy that begins at a later
                    // level has that many fewer, and is counted from below.)
                    let levels = u32::from(own.MipLevels) + copy.base;
                    if desc.is_some()
                        || (own.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && own.DepthOrArraySize == 1)
                    {
                        crate::tiles::show_from(desc.get_or_insert(whole), first, levels);
                    }
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    if copy.pressure_copy.load(std::sync::atomic::Ordering::Relaxed) {
                        // SAFETY: a plain query of a live texture.
                        let levels = u32::from(unsafe { texture.GetDesc() }.MipLevels);
                        from_pressure_base(desc, copy.base, levels);
                    } else {
                        from_base(desc, copy.base);
                    }
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin).inspect(|_| *twin_written = twin.is_some())
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin).inspect(|_| *twin_written = twin.is_some())
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let mut desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            if let Some(floor) = crate::sampler::forced_anisotropy() {
                crate::sampler::floor_anisotropy(&mut desc, floor);
            }
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let mut desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            if let Some(floor) = crate::sampler::forced_anisotropy() {
                crate::sampler::floor_anisotropy(&mut desc, floor);
            }
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin).inspect(|_| *twin_written = twin.is_some())
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin).inspect(|_| *twin_written = twin.is_some())
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out. Supports both 2D and 2D-array views (matching `from_pressure_base`).
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32) {
    let shift = |most: &mut u32, mips: &mut u32, min_lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if *mips != u32::MAX {
            *mips = mips.saturating_sub(lost).max(1);
        }
        *min_lod = (*min_lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            shift(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            shift(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}


/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`, or made small for want of room:
/// `crate::resource::make_small`), which has `levels` levels. What it shows
/// of larger ones is left out: a view that starts above the copy starts at
/// its level 0 and shows as many levels fewer, never more than the copy
/// has (a view past them the host refuses, and the slot read nothing). Of a
/// 2D view or a 2D array view (the title views 2D textures either way).
fn from_pressure_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, levels: u32) {
    let levels = levels.max(1);
    let shift = |most: &mut u32, mips: &mut u32, min_lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base).min(levels - 1);
        if *mips != u32::MAX {
            *mips = mips.saturating_sub(lost).max(1).min(levels - *most);
        }
        *min_lod = (*min_lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            shift(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            shift(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension; `checked`: as 1, except that a texture of the same
/// description placed elsewhere ([`Kin::Moved`]) is kept only when both
/// memories begin and end with the same 4 KiB.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// `VICTORY_KEEP_SHOWN=checked`: as 1, except that a slot written with a
/// texture of the same description placed elsewhere ([`Kin::Moved`]) goes on
/// showing the old one only where both memories begin and end with the same
/// bytes, i.e. the title moved the texture. Otherwise it shows the neutral
/// texture until the new one's upload has run.
///
/// Why: "the same kind elsewhere" also matches a streamer reusing a slot for
/// a different texture of the same size and format (e.g. an albedo where a
/// mask or another character's map was), which renders rainbow-noise texels on
/// the surface until the upload lands.
fn keep_checked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").is_ok_and(|v| v.trim() == "checked"))
}

/// Since the start, under `VICTORY_KEEP_SHOWN=checked`: `[0]` moved slots
/// whose memories began and ended alike (kept), `[1]` moved slots whose
/// memories differed or were unreadable (shown neutral).
static CHECKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether `VICTORY_KEEP_SHOWN_SAFE=1` is enabled (off by default):
/// keeps a live bindless texture shown while a compatible replacement uploads
/// (`Kin::Same | Kin::Moved | Kin::Sized | Kin::Other`), restricting
/// `Kin::Other` to textures with the same dimension, same DXGI format family,
/// same component mapping, and neither being an RT/DSV target, and blocks
/// `R8G8B8A8_UNORM` neutral stand-ins on integer (`UINT`/`SINT`/stencil) SRVs
/// (hand-ported from FoxHound `8e6b4c2`, `readmet3xt-lab`, GPL-3.0).
pub(crate) fn keep_shown_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::flicker_diag::parse_rt_default_flag(
            std::env::var("VICTORY_KEEP_SHOWN_SAFE").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// Shader numeric sampling class of a PC DXGI format (`resource::pc_format`).
/// Prevents `VICTORY_KEEP_SHOWN_SAFE=1` from letting UNORM/FLOAT views stand in
/// for UINT/SINT views (or vice versa) or matching `DXGI_FORMAT_UNKNOWN` / typeless.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleClass {
    Unknown,
    Float,
    Uint,
    Sint,
}

fn sample_class(pc_format: u32) -> SampleClass {
    match pc_format {
        0 => SampleClass::Unknown,
        // Typeless DXGI formats (cannot be sampled directly and must never match).
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90
        | 92 | 94 | 97 => SampleClass::Unknown,
        // SINT formats.
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => SampleClass::Sint,
        // UINT and stencil-plane UINT formats.
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => SampleClass::Uint,
        // UNORM, UNORM_SRGB, SNORM, FLOAT, SHAREDEXP, BCn.
        _ => SampleClass::Float,
    }
}

/// Strict compatibility check for `VICTORY_KEEP_SHOWN_SAFE=1` (hand-ported
/// from FoxHound `8e6b4c2`, `readmet3xt-lab`, GPL-3.0, hardened per F01):
/// resolves `DXGI_FORMAT_UNKNOWN` placed SRV formats via `resource[8]`,
/// rejects `DXGI_FORMAT_UNKNOWN` / typeless and UNORM/FLOAT-vs-UINT/SINT
/// mismatches, checks component swizzle and non-RT/DSV flags across `Moved`,
/// `Sized`, and `Other`, and requires matching DXGI format family.
fn kin_safe(old: &View, new: &View) -> Kin {
    /// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
    const TARGET: u32 = 0x3;
    let read_alike = |fmt_a: u32, swz_a: u32, fmt_b: u32, swz_b: u32| {
        if swz_a != swz_b {
            return false;
        }
        let pc_a = crate::resource::pc_format(fmt_a);
        let pc_b = crate::resource::pc_format(fmt_b);
        let class_a = sample_class(pc_a);
        class_a != SampleClass::Unknown
            && class_a == sample_class(pc_b)
            && crate::resource::family(pc_a) == crate::resource::family(pc_b)
    };
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        let fmt_a = if from[0] != 0 { from[0] } else { a[8] };
        let fmt_b = if to[0] != 0 { to[0] } else { b[8] };
        if (a[12] | b[12]) & TARGET != 0 || !read_alike(fmt_a, from[2], fmt_b, to[2]) {
            return Kin::None;
        }
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if fmt_a == fmt_b && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let look = |view: &View| -> Option<(u32, u32, u32, bool)> {
        match view {
            View::Placed(false, resource, desc) if resource[0] != 1 => {
                let fmt = if desc[0] != 0 { desc[0] } else { resource[8] };
                Some((desc[1], fmt, desc[2], resource[12] & TARGET != 0))
            }
            View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                let target = crate::resource::host_copy(*r as crate::object::This)
                    .is_some_and(|c| c.flags() & TARGET != 0);
                Some((desc[1], desc[0], desc[2], target))
            }
            _ => None,
        }
    };
    match (look(old), look(new)) {
        (Some((dim_a, fmt_a, swz_a, old_target)), Some((dim_b, fmt_b, swz_b, new_target)))
            if dim_a != 0
                && dim_a == dim_b
                && !old_target
                && !new_target
                && read_alike(fmt_a, swz_a, fmt_b, swz_b) =>
        {
            Kin::Other
        }
        _ => Kin::None,
    }
}

/// Whether `old` stays in a slot rewritten with `new` until `new`'s upload
/// runs ([`keep_shown`], [`keep_checked`], [`keep_shown_safe`]).
fn kept_meanwhile(old: &View, new: &View) -> bool {
    let k = if keep_shown_safe() { kin_safe(old, new) } else { kin(old, new) };
    match k {
        Kin::Same => true,
        Kin::Moved if keep_checked() => {
            let same = moved_whole(old, new);
            CHECKED[usize::from(!same)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            same
        }
        kin => kin.kept(keep_shown()),
    }
}

/// Whether the memories of two placed texture views of one description begin
/// and end with the same bytes (4 KiB each end; title memory read as the
/// texture pass reads it). False where either cannot be read.
fn moved_whole(old: &View, new: &View) -> bool {
    let (View::Placed(false, resource, from), View::Placed(false, _, to)) = (old, new) else {
        return false;
    };
    let at = |d: &[u32]| u64::from(d[10]) | u64::from(d[11]) << 32;
    let Some(bytes) = crate::resource::placed_bytes(resource) else {
        return false;
    };
    same_ends(at(from), at(to), bytes, |at, out| crate::host::read_into(at as *const u8, out))
}

/// Whether `[a, a + bytes)` and `[b, b + bytes)` hold the same first and last
/// 4 KiB (all of them under 8 KiB), read by `read` (false: unreadable).
fn same_ends(a: u64, b: u64, bytes: u64, read: impl Fn(u64, &mut [u8]) -> bool) -> bool {
    const END: u64 = 4096;
    if a == 0 || b == 0 || bytes == 0 {
        return false;
    }
    let ends = if bytes <= 2 * END { vec![(0, bytes)] } else { vec![(0, END), (bytes - END, END)] };
    let (mut x, mut y) = (vec![0u8; END as usize * 2], vec![0u8; END as usize * 2]);
    ends.into_iter().all(|(offset, len)| {
        let len = len as usize;
        read(a + offset, &mut x[..len]) && read(b + offset, &mut y[..len]) && x[..len] == y[..len]
    })
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN); moved ones checked: {} with the same bytes kept, {} with other bytes shown neutral (VICTORY_KEEP_SHOWN=checked)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed),
            CHECKED[0].load(Relaxed),
            CHECKED[1].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: &View, new: &View) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(old, new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(old), held(new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// As [`Copied::changes_in_place`], using the 4-record AVX2 scanner
    /// ([`crate::safecopy::changed_fast`]; `VICTORY_HEAP_SYNC_TRIM=1`).
    ///
    /// # Safety
    /// Same as [`Copied::changes_in_place`].
    pub(crate) unsafe fn changes_in_place_fast(
        &self,
        first: u32,
        title: *const u8,
        count: usize,
        bits: &mut Vec<u64>,
        out: &mut Vec<u32>,
    ) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed_fast(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// Checks whether a placed texture view is backed by an already-made,
/// already-uploaded `HostTexture` without invoking `want_level` or allocating
/// a fresh zeroed `HostTexture` (preventing F03 back-to-back `HELD_LEVELS`
/// mip step-ups from binding unuploaded zeroed VRAM on flip/remake).
///
/// Returns:
/// - `Ok(Some(shader_view))` for a ready placed texture view (caller should use
///   `shader_view` directly so `make()` does not re-trigger `want_level`),
/// - `Ok(None)` for non-placed views (caller uses original `view`),
/// - `Err(())` when the placed texture has no `made_copy` or its replacement
///   upload is still pending/in-flight as of `finished`.
fn placed_texture_ready(view: &View, finished: u64) -> Result<Option<View>, ()> {
    const BUFFER: u32 = 1;
    const AHEAD_PENDING: u8 = 1;
    let View::Placed(false, resource, desc) = view else {
        return Ok(None);
    };
    if resource[0] == BUFFER {
        return Ok(None);
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let Some(texture) = crate::resource::texture_at(address, resource) else {
        return Err(());
    };
    let Some(copy) = crate::resource::made_copy(texture) else {
        return Err(());
    };
    if copy.tiled.is_none()
        && !crate::texture::host_wrote(texture as usize)
        && (copy.grown.load(Ordering::Acquire)
            || copy.ahead.load(Ordering::Acquire) == AHEAD_PENDING
            || crate::texture::copy_upload_in_flight(copy.serial, finished))
    {
        return Err(());
    }
    Ok(Some(View::Shader(texture as usize, desc[..10].try_into().ok())))
}

/// Like [`make`], but refuses to allocate or expose an unuploaded replacement
/// `HostTexture` for placed textures during `texture_slots_flip` /
/// `texture_views_remade` (F03 `VICTORY_HELD_LEVELS` guard).
fn make_ready_for_publish(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    finished: u64,
) -> Option<Option<ID3D12Resource>> {
    match placed_texture_ready(view, finished) {
        Ok(Some(resolved)) => make(&resolved, at),
        Ok(None) => make(view, at),
        Err(()) => None,
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rr(size: u64, offset: u64, len: u64) -> (Option<(u64, u32)>, Option<Cut>) {
        let (range, cut) = raw_range(size, offset, len);
        (range.map(|v| (v.first, v.elements)), cut)
    }

    fn range(size: u64, offset: u64, len: u64) -> Option<(u64, u32)> {
        rr(size, offset, len).0
    }

    /// The table of the first review, plus the counterexample it found: 100
    /// bytes of buffer, an offset of 112 — the clamp this replaced viewed bytes
    /// 96 to 99, which the request had asked nothing about.
    #[test]
    fn the_range_stays_inside_the_buffer() {
        assert_eq!(range(1024, 0, 256), Some((0, 64)));
        assert_eq!(range(1024, 768, 512), Some((192, 64)));
        assert_eq!(range(1024, 1024, 16), None, "a start at the end");
        assert_eq!(range(1024, 1040, 16), None, "a start past the end");
        assert_eq!(range(100, 112, 16), None, "no intersection: never the tail");
        assert_eq!(range(100, 96, 16), Some((24, 1)), "the last dword");
        assert_eq!(range(100, 96, 4), Some((24, 1)));
        assert_eq!(range(0, 0, 16), None, "an empty buffer");
        assert_eq!(range(3, 0, 16), None, "no whole dword");
        assert_eq!(range(1024, 0, 0), Some((0, 1)), "the floor of one element stands");
        assert_eq!(range(1024, 0, 1), Some((0, 1)), "as does a length under a dword");
        assert_eq!(range(1024, 3, 16), None, "not on 16 bytes");
        assert_eq!(range(1024, u64::MAX, 16), None, "no wrap, no clamp back");
        assert_eq!(range(1024, 0, u64::MAX), Some((0, 256)), "the length is cut");
    }

    /// Why a request was refused or cut, which is what the counters report.
    #[test]
    fn the_cause_is_the_one_the_counters_would_report() {
        assert_eq!(rr(100, 112, 16), (None, Some(Cut::Past)));
        assert_eq!(rr(1024, 3, 16), (None, Some(Cut::Unaligned)));
        assert_eq!(rr(1024, 0, 0), (Some((0, 1)), Some(Cut::Short)));
        assert_eq!(rr(1024, 768, 512), (Some((192, 64)), Some(Cut::Length)));
        // Nothing cut, nothing refused: no counter is touched at all.
        assert_eq!(rr(1024, 0, 256), (Some((0, 64)), None));
        assert_eq!(rr(1024, 0, 1020), (Some((0, 255)), None), "255 of 256 dwords");
    }

    /// `FirstElement` is 64-bit: a start past the 32-bit element index is kept
    /// as it is, not narrowed to `u32::MAX`.
    #[test]
    fn a_start_past_32_bits_is_kept() {
        let size = 1u64 << 40;
        let offset = (u64::from(u32::MAX) + 10) * 16;
        let range = range(size, offset, 64).expect("inside the buffer");
        assert_eq!(range.0, offset / 4);
        assert!(range.0 > u64::from(u32::MAX));
        assert_eq!(range.1, 16);
    }

    /// `NumElements` is 32-bit: the length alone is cut at `u32::MAX`.
    #[test]
    fn the_length_is_cut_at_32_bits() {
        let size = 1u64 << 40;
        assert_eq!(range(size, 0, u64::MAX), Some((0, u32::MAX)));
    }

    /// An aligned start far past a buffer is still refused: alignment is not a
    /// reason to accept a request, and the check is not reached by the
    /// unaligned case first.
    #[test]
    fn an_aligned_start_past_the_buffer_is_refused() {
        let size = 1u64 << 40;
        assert_eq!(rr(size, 1u64 << 60, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size - 16, 64), (Some((size / 4 - 4, 4)), Some(Cut::Length)));
    }

    /// Every accepted range holds the four things the patch promises, and no
    /// request that the input rules allow is turned away for no reason.
    #[test]
    fn accepted_ranges_hold_their_invariant() {
        let sizes = [0u64, 1, 3, 4, 100, 1024, 4096, 1 << 30];
        let offsets = [0u64, 4, 16, 48, 96, 112, 1024, 1040, 4096, u64::MAX];
        let lens = [0u64, 1, 3, 4, 16, 512, 1 << 20, u64::MAX];
        for size in sizes {
            for offset in offsets {
                for len in lens {
                    let (range, _) = raw_range(size, offset, len);
                    let aligned = offset.is_multiple_of(16);
                    let inside = offset / 4 < size / 4;
                    match range {
                        Some(range) => {
                            assert!(range.elements > 0, "{size} {offset} {len}");
                            assert_eq!(
                                range.first,
                                offset / 4,
                                "{size} {offset} {len}: the start moved"
                            );
                            assert_eq!(range.first % 4, 0, "a raw view starts on 16 bytes");
                            assert!(
                                range.first + u64::from(range.elements) <= size / 4,
                                "{size} {offset} {len}: {} + {} past the buffer",
                                range.first,
                                range.elements
                            );
                        }
                        None => assert!(
                            !(aligned && inside),
                            "{size} {offset} {len}: refused though the rules allow it"
                        ),
                    }
                }
            }
        }
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn pressure_views_clamp_to_the_retained_levels() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_pressure_base(&mut desc, 3, 9);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
        // Never more levels than the copy has (9).
        assert_eq!(view(3, 12, 0.0), (0, 9, 0.0));
        // A copy made small for want of room (`resource::make_small`): the
        // title's level 8 on, 4 levels; a view of the whole texture shows
        // all of it, one of its last level that one.
        let small = |first, levels| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            from_pressure_base(&mut desc, 8, 4);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels)
        };
        assert_eq!(small(0, 12), (0, 4));
        assert_eq!(small(0, u32::MAX), (0, u32::MAX));
        assert_eq!(small(11, 1), (3, 1));
        assert_eq!(small(13, 1), (3, 1), "past the copy: its last level");
        // A 2D array view of it shifts the same way.
        let mut array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC7_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 2,
                    MipLevels: 10,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        from_pressure_base(&mut array, 8, 4);
        // SAFETY: the member its dimension says.
        let t = unsafe { array.Anonymous.Texture2DArray };
        assert_eq!((t.MostDetailedMip, t.MipLevels), (0, 4));
    }

    /// 2D textures and arrays have a neutral stand-in by default; with
    /// `VICTORY_NEUTRAL_ALL_KINDS=1`, 1D, 3D and cube textures (and arrays) get
    /// a real stand-in of their own kind while MSAA, buffers and integer views
    /// keep null views.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |format, dimension| View::Shader(0, Some([format, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            // Unset (off) keeps today's behaviour: only 2D and 2D array get a stand-in.
            assert!(neutral_for_with(&view(98, 4), at, false).is_some());
            assert!(neutral_for_with(&view(98, 5), at, false).is_some());
            for dimension in [2, 3, 6, 7, 8, 9, 10] {
                assert!(neutral_for_with(&view(98, dimension), at, false).is_none(), "off dimension {dimension}");
            }
            // When the env var is unset, `neutral_for` matches the off path.
            if !neutral_all_kinds() {
                for dimension in [2, 3, 8, 9, 10] {
                    assert!(neutral_for(&view(98, dimension), at).is_none(), "default dimension {dimension}");
                }
            }
            // Enabled (`VICTORY_NEUTRAL_ALL_KINDS=1`): 1D, 2D, 3D and 6-face cubes get
            // stand-ins of the right D3D12 resource dimension and face count.
            for (dimension, res_dim, depth_or_array) in [
                (2u32, D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1u16),
                (3, D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
                (4, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1),
                (5, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1),
                (8, D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
                (9, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
                (10, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
            ] {
                let resource = neutral_for_with(&view(98, dimension), at, true)
                    .unwrap_or_else(|| panic!("expected stand-in for dimension {dimension}"));
                let desc = resource.GetDesc();
                assert_eq!(desc.Dimension, res_dim, "dimension {dimension}");
                assert_eq!((desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels), (1, 1, depth_or_array, 1));
                assert_eq!(desc.Format, DXGI_FORMAT_R8G8B8A8_UNORM);
            }
            // MSAA, buffer and integer views stay null even when enabled.
            for dimension in [1, 6, 7] {
                assert!(neutral_for_with(&view(98, dimension), at, true).is_none(), "on non-neutral dim {dimension}");
            }
            for format in [42, 43, 47] {
                assert!(neutral_for_with(&view(format, 8), at, true).is_none(), "on int format {format}");
                assert!(neutral_for_with(&view(format, 9), at, true).is_none(), "on int cube format {format}");
            }
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Decision logic of [`neutral_choice`] across every view dimension, view
    /// variant, and format class (float, unorm, snorm, depth/stencil, uint,
    /// sint), and verifying that `all_kinds = false` keeps today's null views.
    #[test]
    fn neutral_stand_in_choice_by_dimension_and_format_class() {
        let shader = |format, dimension| View::Shader(0, Some([format, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
        let placed = |res_dim, res_fmt, view_fmt, view_dim| {
            let mut resource = [0u32; 14];
            resource[0] = res_dim;
            resource[8] = res_fmt;
            let mut desc = [0u32; 16];
            desc[0] = view_fmt;
            desc[1] = view_dim;
            desc[2] = 5768;
            View::Placed(false, resource, desc)
        };

        // 1. View dimension mapping when enabled vs unset (off).
        let expected_on = [
            (2u32, Neutral::Line, D3D12_SRV_DIMENSION_TEXTURE1D),
            (3, Neutral::Line, D3D12_SRV_DIMENSION_TEXTURE1DARRAY),
            (4, Neutral::Flat, D3D12_SRV_DIMENSION_TEXTURE2D),
            (5, Neutral::Flat, D3D12_SRV_DIMENSION_TEXTURE2DARRAY),
            (8, Neutral::Volume, D3D12_SRV_DIMENSION_TEXTURE3D),
            (9, Neutral::Cube, D3D12_SRV_DIMENSION_TEXTURECUBE),
            (10, Neutral::Cube, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY),
        ];
        for (dim, kind, srv_dim) in expected_on {
            let (chosen_kind, desc) = neutral_choice(&shader(28, dim), true).expect("stand-in when on");
            assert_eq!((chosen_kind, desc.ViewDimension, desc.Format), (kind, srv_dim, DXGI_FORMAT_R8G8B8A8_UNORM));
            // SAFETY: union member matches `desc.ViewDimension`.
            unsafe {
                match srv_dim {
                    D3D12_SRV_DIMENSION_TEXTURE1D => assert_eq!(desc.Anonymous.Texture1D.MipLevels, 1),
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                        assert_eq!((desc.Anonymous.Texture1DArray.MipLevels, desc.Anonymous.Texture1DArray.ArraySize), (1, 1));
                    }
                    D3D12_SRV_DIMENSION_TEXTURE2D => assert_eq!(desc.Anonymous.Texture2D.MipLevels, 1),
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                        assert_eq!((desc.Anonymous.Texture2DArray.MipLevels, desc.Anonymous.Texture2DArray.ArraySize), (1, 1));
                    }
                    D3D12_SRV_DIMENSION_TEXTURE3D => assert_eq!(desc.Anonymous.Texture3D.MipLevels, 1),
                    D3D12_SRV_DIMENSION_TEXTURECUBE => assert_eq!(desc.Anonymous.TextureCube.MipLevels, 1),
                    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                        assert_eq!((desc.Anonymous.TextureCubeArray.MipLevels, desc.Anonymous.TextureCubeArray.NumCubes), (1, 1));
                    }
                    _ => unreachable!(),
                }
            }
            // Off (unset): only 2D and 2D array get a stand-in; 1D, 3D, cube keep today's null views.
            let off = neutral_choice(&shader(28, dim), false);
            assert_eq!(off.is_some(), matches!(dim, 4 | 5), "off dim {dim}");
        }
        // Unknown, buffer, and MSAA dimensions always stay null.
        for dim in [0u32, 1, 6, 7, 11] {
            assert!(neutral_choice(&shader(28, dim), false).is_none());
            assert!(neutral_choice(&shader(28, dim), true).is_none());
        }
        // Non-texture / non-SRV views always stay null.
        assert!(neutral_choice(&View::Shader(0, None), true).is_none());
        assert!(neutral_choice(&View::Unordered(0, 0, Some([28, 4, 0, 0, 0, 0, 0, 0, 0, 0])), true).is_none());
        assert!(neutral_choice(&View::Constant(0x1000, 256), true).is_none());
        assert!(neutral_choice(&placed(1, 28, 28, 4), true).is_none());
        assert!(neutral_choice(&View::Placed(true, [3, 0, 0, 0, 0, 0, 0, 0, 28, 0, 0, 0, 0, 0], [28, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), true).is_none());

        // 2. Format classes: float, unorm, snorm, depth SRVs get a stand-in;
        //    uint, sint, and stencil SRVs get a typed null view when on.
        let float_formats = [2u32, 10, 26, 41, 54, 67, 95, 96];
        let unorm_formats = [24u32, 28, 29, 61, 71, 83, 98, 99];
        let snorm_formats = [13u32, 31, 51, 63, 81, 84];
        let depth_srv_formats = [21u32, 41, 46, 56, 119];
        let uint_formats = [3u32, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62];
        let sint_formats = [4u32, 8, 14, 18, 32, 38, 43, 52, 59, 64];
        let stencil_srv_formats = [22u32, 47, 120];

        for dim in [2u32, 3, 4, 5, 8, 9, 10] {
            for &fmt in float_formats
                .iter()
                .chain(&unorm_formats)
                .chain(&snorm_formats)
                .chain(&depth_srv_formats)
            {
                assert!(neutral_choice(&shader(fmt, dim), true).is_some(), "expected stand-in for fmt {fmt} dim {dim}");
                assert_eq!(
                    neutral_choice(&shader(fmt, dim), false).is_some(),
                    matches!(dim, 4 | 5),
                    "off path for fmt {fmt} dim {dim}"
                );
            }
            for &fmt in uint_formats.iter().chain(&sint_formats).chain(&stencil_srv_formats) {
                assert!(neutral_choice(&shader(fmt, dim), true).is_none(), "expected null for integer fmt {fmt} dim {dim}");
                // Unset keeps today's exact path (2D/2DArray untouched, 1D/3D/cube null).
                assert_eq!(
                    neutral_choice(&shader(fmt, dim), false).is_some(),
                    matches!(dim, 4 | 5),
                    "off untouched for integer fmt {fmt} dim {dim}"
                );
            }
        }

        // 3. Placed views inherit format from `resource[8]` when `desc[0] == 0`.
        assert_eq!(neutral_choice(&placed(3, 10, 0, 9), true).map(|(k, _)| k), Some(Neutral::Cube));
        assert_eq!(neutral_choice(&placed(4, 28, 0, 8), true).map(|(k, _)| k), Some(Neutral::Volume));
        assert!(neutral_choice(&placed(3, 42, 0, 9), true).is_none());
        assert!(neutral_choice(&placed(4, 43, 0, 8), true).is_none());
        assert!(neutral_choice(&placed(3, 10, 0, 9), false).is_none());
        assert!(neutral_choice(&placed(4, 28, 0, 8), false).is_none());
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn packed_little_textures_leave_their_neighbours_alone() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        // Four 512-byte textures one after another in one 4 KiB block.
        let base = 0x7_2000_0000u64;
        let little = |n: u64| (base + n * 0x200, base + n * 0x200 + 0x200);
        for n in 0..4u32 {
            let (a, b) = little(u64::from(n));
            assert!(spans.note(10 + n, a, b, true).is_empty(), "texture {n}");
        }
        // Each written again: still nobody else made stale.
        for n in (0..4u32).rev() {
            let (a, b) = little(u64::from(n));
            assert!(spans.note(10 + n, a, b, true).is_empty());
        }
        assert_eq!(spans.slots_at(little(2).0), vec![12]);
        // A view starting inside one of them (not at its start) takes its
        // place, and only its while it ends inside it too; one reaching into
        // the next takes that one's as well.
        assert_eq!(spans.note(20, little(1).0 + 0x40, little(1).0 + 0x1c0, true), vec![11]);
        assert_eq!(spans.note(21, little(2).0 + 0x40, little(2).0 + 0x240, true), vec![12, 13]);
        assert_eq!(spans.slots_at(little(0).0), vec![10]);
        // A large texture keeps its whole 4 KiB head: a view 2 KiB in is
        // inside it, one 8 KiB in is not.
        let big = 0x7_3000_0000u64;
        assert!(spans.note(30, big, big + 0x40000, true).is_empty());
        assert_eq!(spans.note(31, big + 0x800, big + 0x40800, true), vec![30]);
        assert!(spans.note(32, big + 0x2000, big + 0x42000, true).is_empty());
    }

    /// The head rule's test: the later view begins within the earlier one's
    /// first 4 KiB, or within all of it if it is shorter.
    #[test]
    fn heads_meet_inside_the_shorter_head() {
        assert!(heads_meet(0x1000, 0x5000, 0x1800, 0x2000));
        assert!(heads_meet(0x1800, 0x2000, 0x1000, 0x5000), "either order");
        assert!(!heads_meet(0x1000, 0x5000, 0x2000, 0x3000), "past the 4 KiB head");
        assert!(!heads_meet(0x1000, 0x1100, 0x1100, 0x1200), "right after a short one");
        assert!(heads_meet(0x1000, 0x1100, 0x10ff, 0x1200));
        assert!(heads_meet(0x1000, 0x1100, 0x1000, 0x1080), "the same start");
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// `VICTORY_VEHICLE_STREAM_SAFE=1`: `Spans::note_with_changes` and
    /// `Spans::forget` report exact `0 -> 1` (`entered_start`), `1 -> 0`
    /// (`left_starts`), and clash eviction transitions without spuriously
    /// deactivating shared or same-start updated textures.
    #[test]
    fn vehicle_stream_spans_track_enter_leave_and_stale_transitions() {
        let mut spans = Spans::default();
        // First slot for 0x10_0000: 0 -> 1 reports entered_start.
        let c = spans.note_with_changes(1, 0x10_0000, 0x14_0000, true, true);
        assert_eq!(c.entered_start, Some(0x10_0000));
        assert!(c.left_starts.is_empty());

        // Second slot for same texture: already present, neither enter nor leave.
        let c = spans.note_with_changes(2, 0x10_0000, 0x14_0000, true, true);
        assert_eq!(c.entered_start, None);
        assert!(c.left_starts.is_empty());

        // Forgetting slot 1 leaves slot 2 viewing 0x10_0000 -> NOT left yet.
        assert_eq!(spans.forget(1), None);
        // Forgetting slot 2 empties 0x10_0000 -> 1 -> 0 transition!
        assert_eq!(spans.forget(2), Some(0x10_0000));

        // Re-binding 0x10_0000 to slot 3 (slot move) reports entered_start again.
        let c = spans.note_with_changes(3, 0x10_0000, 0x14_0000, true, true);
        assert_eq!(c.entered_start, Some(0x10_0000));
        assert!(c.left_starts.is_empty());

        // Updating slot 3 at the same start with a different length keeps 0x10_0000 live.
        let c = spans.note_with_changes(3, 0x10_0000, 0x18_0000, true, true);
        assert_eq!(c.entered_start, None);
        assert!(c.left_starts.is_empty());

        // A newer view clashing inside HEAD evicts 0x10_0000 into left_starts and enters 0x10_0800.
        let c = spans.note_with_changes(4, 0x10_0800, 0x12_0800, true, true);
        assert_eq!(c.stale_slots, vec![3]);
        assert_eq!(c.left_starts, vec![0x10_0000]);
        assert_eq!(c.entered_start, Some(0x10_0800));

        // Overwriting slot 4 with another non-clashing address leaves 0x10_0800 and enters 0x20_0000.
        let c = spans.note_with_changes(4, 0x20_0000, 0x24_0000, true, true);
        assert_eq!(c.left_starts, vec![0x10_0800]);
        assert_eq!(c.entered_start, Some(0x20_0000));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
        // Integer texture views (e.g. R32_UINT holding packed R9G9B9E5 GI/reflection
        // texels) also set VIEW_INTEGER with stride=None so strict UAV clamping skips them.
        let tex_uav = |format| View::Unordered(0, 0, Some([format, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(view_kind(&tex_uav(42)), VIEW_INTEGER, "R32_UINT 2D UAV");
        assert_eq!(view_stride(&tex_uav(42)), None);
        assert_eq!(view_kind(&tex_uav(43)), VIEW_INTEGER | VIEW_SIGNED, "R32_SINT 2D UAV");
        assert_eq!(view_kind(&tex_uav(26)), 0, "R11G11B10_FLOAT 2D UAV");
        assert_eq!(view_kind(&tex_uav(10)), 0, "R16G16B16A16_FLOAT 2D UAV");
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096, false));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096, false));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000, false));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096, false));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096, false));
    }

    #[test]
    fn formats_without_buffer_support_fail_the_host_check() {
        let Some(host) = host() else {
            eprintln!("no host GPU; skipped");
            return;
        };
        for format in [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_D32_FLOAT] {
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: format,
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            }
            .unwrap();
            assert_eq!(support.Support1.0 & D3D12_FORMAT_SUPPORT1_BUFFER.0, 0);
            assert!(
                !buffer_view_ok(format, 0, 16, 0, false, 4096, false),
                "format {} has no buffer support, but its view passed validation",
                format.0
            );
        }
    }

    #[test]
    fn a_srv_buffer_format_is_not_necessarily_a_uav_format() {
        let Some(host) = host() else {
            eprintln!("no host GPU; skipped");
            return;
        };
        let format = DXGI_FORMAT_R32G32B32_FLOAT;
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: a plain query into our own structure.
        unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .unwrap();
        assert_ne!(support.Support1.0 & D3D12_FORMAT_SUPPORT1_BUFFER.0, 0);
        let uav = support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
        assert!(buffer_view_ok(format, 0, 16, 0, false, 4096, false));
        assert_eq!(buffer_view_ok(format, 0, 16, 0, false, 4096, true), uav);
    }

    #[test]
    fn supported_typed_buffer_views_stay_available() {
        let Some(_) = host() else {
            eprintln!("no host GPU; skipped");
            return;
        };
        for format in [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT] {
            for uav in [false, true] {
                assert!(buffer_view_ok(format, 2, 16, 0, false, 4096, uav));
                assert!(!buffer_view_ok(format, 1020, 16, 0, false, 4096, uav));
                assert!(!buffer_view_ok(format, 0, 0, 0, false, 4096, uav));
            }
        }
    }

    #[test]
    fn listed_texture_reuse_clears_only_an_unwritten_twin() {
        let Some(_) = host() else { return };
        let mut heap = HostHeap::new_with(false, 4, Some(4095), Some(128)).unwrap();
        heap.raw = 2048;
        heap.twins = (0..128).map(|_| false.into()).collect();
        let mut views = ListViews::new().unwrap();
        let index = heap.dynamic(1).unwrap();
        let memory = vec![0u64; 2048];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let words = [42, 1, 5768, 0, 0, 0, 32, 0, 0, 0];
        let buffer = |views: &ListViews| {
            buffer_srv(addr, 4096, srv_desc(&words), views.slot(0), Some(views.slot(1))).unwrap()
        };
        let entry = |kept, twin_written| {
            let view = View::Shader(0, Some(words));
            ListView {
                twin: twinned(&view), view, at: 0, twin_written, stride_word: 0, kept,
                listed: Listed { kind: None, texture: false, ready: (0, 0, false), tabled: None },
                entry: victory_shader::emit::MARK_SINK_ENTRY,
                twin_entry: victory_shader::emit::MARK_SINK_ENTRY,
                buf_copy: None,
                buf_copy_gen: 0,
            }
        };
        let key = [0; 3];
        let original = buffer(&views);
        views.made.insert(key, entry(original.clone(), true));
        heap.emit_listed(index, &views.made[&key], &views, true, None, &mut Default::default());
        views.made.clear();
        // Model the texture producer's result with a valid primary and keep
        // the original backing alive throughout both policy checks.
        let texture = View::Shader(0, Some([98, 4, 5768, 0, 0, 1, 0, 1, 0, 0]));
        let kept = neutral_for(&texture, views.slot(0)).unwrap();
        views.made.insert(key, entry(Some(kept), false));
        let shown = || heap.twins[index as usize].load(std::sync::atomic::Ordering::Relaxed);
        let counts_now = || LIST_TWIN_COPIES.each_ref().map(|v| v.load(std::sync::atomic::Ordering::Relaxed));
        let before = counts_now();
        heap.emit_listed(index, &views.made[&key], &views, false, None, &mut Default::default());
        assert!(shown());
        if !crate::cpu_counts::enabled() {
            assert_eq!(counts_now(), before);
        }
        let before_clear = counts_now();
        heap.emit_listed(index, &views.made[&key], &views, true, None, &mut Default::default());
        assert!(!shown());
        assert_eq!(counts_now(), [before_clear[0], before_clear[1] + 1]);
        let restored = buffer(&views);
        views.made.insert(key, entry(restored, true));
        heap.emit_listed(index, &views.made[&key], &views, true, None, &mut Default::default());
        assert!(shown());
        drop(original);
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    #[test]
    fn primary_window_includes_only_the_prefix_and_requested_dwords() {
        assert_eq!(raw_window_below(0x5b8, 0, 14, 4), Some((0x5b0 / 4, 16, 8)));
        assert_eq!(raw_window_below(4, 1, 3, 4), Some((0, 5, 8)));
        for (offset, first, count, stride) in [
            (16, 0, 14, 4), (2, 0, 14, 4), (4, 0, 0, 4), (4, 0, 3, 0),
            (4, 0, 1, 2), (4, u64::MAX, 4, 4), (4, 0, u32::MAX / 4, 4),
        ] {
            assert_eq!(raw_window_below(offset, first, count, stride), None);
        }
    }

    #[test]
    fn listed_primary_uses_the_shifted_window_or_restores_the_structured_view() {
        let (Some(host), Some(views)) = (host(), ListViews::new()) else { return };
        let memory = vec![0u32; 8192];
        let address = (memory.as_ptr() as u64).next_multiple_of(4096);
        let resource = memory.as_ptr() as usize;
        crate::shadow::register(resource, address, 4096);
        let shadow = crate::shadow::find(address, 4096).unwrap();
        let offset = shadow.offset(address);
        let first = ((24 - offset % 16) % 16) / 4;
        let structured = D3D12_BUFFER_SRV { FirstElement: first, NumElements: 14, StructureByteStride: 4, ..Default::default() };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: structured },
        };
        let at = views.slot(0);
        let read = || {
            let mut bytes = [0; 16];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        // Outside the active pair this must always make the stable descriptor.
        buffer_srv(address, 4096, desc, at, None).unwrap();
        let stable = read();
        views.with_slots(0, || buffer_srv(address, 4096, desc, at, Some(views.slot(1)))).unwrap();
        let made = read();
        crate::shadow::unregister(resource, address);

        let (lower, count, by) = raw_window_below(offset, first, 14, 4).unwrap();
        let mut padded = desc;
        padded.Format = DXGI_FORMAT_R32_TYPELESS;
        padded.Anonymous.Buffer = raw_buffer_srv(lower, count);
        // SAFETY: this live CPU heap slot and the same range within the shadow.
        let start = unsafe {
            host.device.CreateShaderResourceView(&shadow.buffer, Some(&padded), at);
            shadow.buffer.GetGPUVirtualAddress() + lower * 4
        };
        let supported = move_raw(at, start, count * 4, by);
        assert_eq!(made, if primary_enabled() && supported { read() } else { stable });
    }

    #[test]
    fn shifted_primary_and_twin_cover_the_same_instance_bytes() {
        let (first, count, by) = raw_window_below(0x5b8, 0, 14, 4).unwrap();
        let start = 0x1000_0000 + first * 4;
        let raw = [start as u32, 0, count * 4, 0xfeed];
        let mut primary = raw;
        let mut twin = raw;
        let handle = |words: &mut [u32; 4]| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: words.as_mut_ptr() as usize };
        assert!(move_raw(handle(&mut primary), start, count * 4, by));
        let (twin_first, twin_count, twin_by) = twin_window(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096).unwrap();
        assert!(move_raw(handle(&mut twin), 0x1000_0000 + twin_first * 4, twin_count * 4, twin_by + by));
        assert_eq!(primary, [0x1000_05b8, 0, 56, 0xfeed]);
        assert_eq!(twin, primary);
    }

    #[test]
    fn list_twin_switch_uses_the_selected_vendor_only_in_auto() {
        for amd in [true, false] {
            assert_eq!(list_twins_setting(None, amd), amd);
            assert!(!list_twins_setting(Some("0"), amd));
            assert!(list_twins_setting(Some("1"), amd));
        }
    }

    /// The first and last pairs are writable only inside their own builds.
    #[test]
    fn a_list_views_twin_slot_may_be_moved() {
        let Some(views) = ListViews::new() else { return };
        for i in [0, ListViews::SLOTS - 2] {
            let at = views.slot(i);
            let twin = views.slot(i + 1);
            views.with_slots(i, || {
                assert!(listed_slot(at, 0));
                assert!(listed_slot(twin, 1));
                assert!(!listed_slot(at, 1));
                assert!(!listed_slot(twin, 0));
                assert!(!listed_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: twin.ptr + views.step }, 1));
                if let Some(staged) = staged(false, 1) {
                    assert!(!listed_slot(staged, 1));
                }
            });
            assert!(!listed_slot(twin, 1));
            assert!(!listed_slot(at, 0));
        }
        assert!(!listed_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }, 1));
    }

    /// A list's twin of a raw view 8 bytes off 16 is moved there, not left
    /// null, on a card whose descriptors [`move_raw`] knows.
    #[test]
    fn a_list_views_unaligned_twin_is_moved() {
        let (Some(host), Some(views)) = (host(), ListViews::new()) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let twin = views.slot(1);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 8, NumElements: 100, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // SAFETY: a slot of this thread's list views, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), twin);
            buffer.GetGPUVirtualAddress() + 32
        };
        let mut before = [0u8; 16];
        assert!(crate::host::read_into(twin.ptr as *const u8, &mut before));
        let known = before[..8] == start.to_le_bytes() && before[8..12] == 400u32.to_le_bytes();
        eprintln!("list twin descriptor matches move_raw: {known}, AMD adapter: {}", crate::indirect::amd(&host.device));
        views.with_slots(0, || {
            assert!(!move_twin(twin, start, 400, 8, false));
            assert_eq!(move_twin(twin, start, 400, 8, true), known, "moved where the descriptor is known");
        });
        if known {
            let mut after = [0u8; 16];
            assert!(crate::host::read_into(twin.ptr as *const u8, &mut after));
            assert_eq!(after[..8], (start + 8).to_le_bytes());
            assert_eq!(after[8..12], 392u32.to_le_bytes());
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        // Memory no title buffer lies over. The table of title buffers is the
        // process's, kept by address: another test's buffer (a big one at an
        // address not on 16 bytes: the view is on its elements there, and
        // gets that buffer's copy) can cover memory given back and handed to
        // this test, which then failed now and then in the whole suite. The
        // memory refused is kept until the end, so it is not handed out again.
        let mut refused = Vec::new();
        let (memory, start) = loop {
            let memory = vec![0u64; 1 << 13];
            let start = (memory.as_ptr() as u64).next_multiple_of(4096);
            if !crate::shadow::small_buffer_in(start, 4096, u64::MAX) && crate::shadow::in_buffer(start, 4096).is_none() {
                break (memory, start);
            }
            refused.push(memory);
        };
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(
                width(&v),
                crate::shadow::exact_alloc_size(len),
                "view at {:#x}: title buffer {:?}, copy {:?}",
                start + off,
                crate::shadow::in_buffer(start + off, len),
                crate::shadow::find(start + off, len).map(|s| s.span())
            );
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// A slot given up as streamed out whose memory comes back is taken
    /// first, ahead of slots written later and never looked at; one noted
    /// as changed the usual way keeps its place among them (upstream
    /// 5b6d24c7's test).
    #[test]
    fn a_streamed_out_slot_whose_memory_came_back_goes_first() {
        let mut q = TextureQueue::default();
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.changed_soon(3, 9, 9);
        q.changed(4, 9, 9);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        assert_eq!(order[0], 3);
        assert_eq!(order.len(), 10);
        // Taken with a pass of one slot alone.
        assert_eq!(q.due(9, 1)[0].0, 3);
        // Written again the usual way, it loses its place in front: a slot
        // written after it goes first, as the newest write.
        q.changed(3, 10, 10);
        q.written(20, 11, 0, false);
        assert_eq!(q.due(11, 100)[0].0, 20);
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8, 0]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        // The census made with the slots due is the census.
        for at in [0, 9, frame, u64::MAX] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A slot uploaded whole that waits for a look again is counted apart:
    /// not as waiting for its memory, and not as the oldest due slot.
    #[test]
    fn slots_waiting_for_a_look_again_are_not_waiting_for_their_memory() {
        let mut q = TextureQueue::default();
        q.written(1, 1, 0, false);
        q.written(2, 5, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w1, w2) = (write(&q, 1), write(&q, 2));
        // Slot 1 uploaded whole at frame 10, looked at again from frame 14;
        // slot 2's memory not there at frame 10.
        q.recheck(1, w1, 14, (0x1_0000, 4096), 7, 0, 10);
        q.later(2, w2, 10, 4);
        let c = q.census(20);
        assert_eq!((c[2], c[5]), (1, 1));
        assert_eq!(c[4], 15, "the oldest is slot 2's write, not slot 1's");
        for at in [0, 12, 20] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures smaller than the 4 KiB head, back to back: the colour tables
    /// far buildings take their walls' tint from are 256 bytes each (three of
    /// a run's log, where writing one made its neighbours null and the walls
    /// black). Writing any of them leaves the others; one written where
    /// another lies still takes its place.
    #[test]
    fn small_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xc_042b_e000u64;
        let table = |from: u64| (at + from, at + from + 0x100);
        let (a, b, c) = (table(0), table(0x100), table(0xa00));
        assert!(spans.note(76_523, a.0, a.1, true).is_empty());
        assert!(spans.note(97_420, b.0, b.1, true).is_empty());
        assert!(spans.note(127_320, c.0, c.1, true).is_empty());
        assert!(spans.note(76_523, a.0, a.1, true).is_empty());
        assert_eq!(spans.slots_at(a.0), vec![76_523]);
        assert_eq!(spans.slots_at(b.0), vec![97_420]);
        // Inside another's bytes: that one is stale, its neighbour is not.
        assert_eq!(spans.note(5, a.0 + 0x80, a.0 + 0x180, true), vec![76_523, 97_420]);
        assert_eq!(spans.slots_at(c.0), vec![127_320]);
        // At the same start with another length, as before.
        assert_eq!(spans.note(6, c.0, c.0 + 0x400, true), vec![127_320]);
        // A larger texture's head is its first 4 KiB, as before.
        let big = 0xb_86bf_8000u64;
        assert!(spans.note(7, big, big + 0x2c000, true).is_empty());
        assert_eq!(spans.note(8, big + 0x800, big + 0x800 + 0x2c000, true), vec![7]);
        assert!(spans.note(9, big + 0x2800, big + 0x2800 + 0x2c000, true).is_empty());
    }

    /// Views at address 0 describe no memory: the title writes them one
    /// after the other, each of its own size, and none makes another stale
    /// (108,157 of a run's 139,485 stale views were these).
    #[test]
    fn views_of_no_memory_take_no_place() {
        let mut spans = Spans::default();
        assert!(spans.note(11_680, 0, 0x1000, true).is_empty());
        assert!(spans.note(11_681, 0, 0x4000, true).is_empty());
        assert!(spans.note(11_682, 0, 0xc0_0000, true).is_empty());
        assert!(spans.slots_at(0).is_empty());
        // One that had memory and is written with none is forgotten there.
        let at = 0xc_042b_e000u64;
        assert!(spans.note(3, at, at + 0x100, true).is_empty());
        assert!(spans.note(3, 0, 0x100, true).is_empty());
        assert!(spans.slots_at(at).is_empty());
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// `VICTORY_REMAP_EVERY_HEAP`'s history (upstream 6affb2ea): ranges
    /// that touch merge until a heap takes them, each cursor gets what came
    /// after it, and a cursor behind a dropped range is told to rescan.
    #[test]
    fn remap_history_delivers_extended_ranges_and_detects_eviction() {
        let mut history = RemapQueue::new();
        assert!(!history.record(10, 20, 2));
        assert!(!history.record(20, 30, 2));
        let captured = history.latest;
        assert_eq!(history.snapshot(0), Some(vec![(10, 30)]));
        assert!(!history.record(30, 40, 2));
        assert_eq!(history.snapshot(captured), Some(vec![(30, 40)]));
        assert!(history.record(60, 70, 2));
        assert_eq!(history.snapshot(0), None);
        assert_eq!(history.snapshot(captured), Some(vec![(30, 40), (60, 70)]));
        assert_eq!(history.snapshot(history.latest), Some(Vec::new()));
        assert_eq!(history.ranges.len(), 2);
    }

    /// The same (upstream 2fe2d4cc): overlapping bursts nobody took yet
    /// are joined when the history is full instead of dropping history,
    /// and disjoint ranges past the limit still drop it.
    #[test]
    fn remap_history_compacts_unpublished_bursts_without_evicting() {
        let mut history = RemapQueue::new();
        assert!(!history.record(20, 30, 4));
        assert!(!history.record(10, 20, 4));
        assert!(!history.record(15, 25, 4));
        assert_eq!(history.ranges.len(), 1);
        let first = history.latest;
        assert_eq!(history.snapshot(0), Some(vec![(10, 30)]));
        for _ in 0..20 {
            assert!(!history.record(100, 200, 4));
            assert!(!history.record(300, 400, 4));
            assert!(!history.record(150, 250, 4));
        }
        assert_eq!(history.evicted, 0);
        let mut from_zero = history.snapshot(0).unwrap();
        join(&mut from_zero);
        assert_eq!(from_zero, vec![(10, 30), (100, 250), (300, 400)]);
        let mut from_first = history.snapshot(first).unwrap();
        join(&mut from_first);
        assert_eq!(from_first, vec![(100, 250), (300, 400)]);
        assert!(history.ranges.len() <= 4);
        let mut small = RemapQueue::new();
        assert!(!small.record(10, 20, 2));
        assert!(!small.record(30, 40, 2));
        assert!(small.record(50, 60, 2));
        assert_eq!(small.snapshot(0), None);
        assert_eq!(small.ranges.len(), 2);
        let mut none = RemapQueue::new();
        assert!(none.record(1, 2, 0));
        assert_eq!(none.snapshot(0), None);
        assert!(none.ranges.is_empty());
    }

    /// With the history, two view heaps each make their own slot due for
    /// the same range (the stable list gives it to the first only); a
    /// heap behind a dropped range rescans once; a refresh that matched
    /// nothing still moves the cursor on (upstream 6affb2ea, 2fe2d4cc).
    #[test]
    fn remap_history_reaches_every_heap() {
        let (Some(heap), Some(other)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        let due = |h: &HostHeap, at: u64| -> Vec<u32> { h.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        for (h, slot) in [(&heap, 1), (&other, 3)] {
            assert!(h.note_buffer(slot, Some(&view(at)), false).is_empty());
            let (queued, write) = h.texture_slots_due(u64::MAX, 8).0[0];
            assert_eq!(queued, slot);
            h.texture_slot_done(slot, write, None);
        }
        let history = Mutex::new(RemapQueue::new());
        *heap.remap_cursor.lock().unwrap() = 0;
        *other.remap_cursor.lock().unwrap() = 0;
        history.lock().unwrap().record(at, at + 0x1000, 8);
        assert_eq!(heap.refresh_remapped(&history, 50), 1);
        assert_eq!(other.refresh_remapped(&history, 50), 1);
        assert_eq!(heap.refresh_remapped(&history, 51), 0);
        assert_eq!(due(&heap, 51), [1]);
        assert_eq!(due(&other, 51), [3]);
        for (h, slot) in [(&heap, 1), (&other, 3)] {
            let write = h.texture_slots_due(51, 8).0[0].1;
            h.texture_slot_done(slot, write, None);
        }
        // Unrelated memory: nothing due, the cursor moves on anyway.
        history.lock().unwrap().record(at + 0x10_0000, at + 0x10_1000, 2);
        assert_eq!(heap.refresh_remapped(&history, 52), 0);
        assert_eq!(*heap.remap_cursor.lock().unwrap(), history.lock().unwrap().latest);
        // A burst drops history `other` had not taken: it rescans once.
        {
            let mut ranges = history.lock().unwrap();
            ranges.published = ranges.latest;
            ranges.record(at + 0x20_0000, at + 0x20_1000, 1);
            ranges.published = ranges.latest;
            ranges.record(at + 0x30_0000, at + 0x30_1000, 1);
        }
        assert_eq!(other.refresh_remapped(&history, 53), 1);
        assert_eq!(other.refresh_remapped(&history, 54), 0);
        assert_eq!(due(&other, 54), [3]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(|_| true).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(|_| true).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(|_| true), [0, 63, 64, 130, 199]);
        assert_eq!(set.all(|slot| slot % 2 == 0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
        // Notes that change nothing (taken out of a queue that does not
        // hold the slot, made as the queue holds it) leave it as it is,
        // and its marks say what it holds.
        let marks = |heap: &HostHeap| (0..8).map(|i| heap.queued(i)).collect::<Vec<_>>();
        let held = |queued: &[u32]| (0..8).map(|i| queue_marks().then_some(queued.contains(&i))).collect::<Vec<_>>();
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(5, false, false, frame + 4 + TABLED_FRAMES);
        heap.queue_texture(2, true, true, frame + 4 + TABLED_FRAMES);
        heap.tabled_in(6, true, frame + 4 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), [2]);
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(2, false, false, frame + 5 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), []);
        assert_eq!(marks(&heap), held(&[]));
    }

    /// A slot written after its first table read of a frame waits for its
    /// grace frames; a later read in that frame takes it out only with
    /// `VICTORY_TABLED_REREAD=1` (`tabled_in_as`'s `reread`).
    #[test]
    fn a_slot_written_after_its_read_leaves_at_the_next_read_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        if !tabled_out() || !queue_marks() {
            return;
        }
        let frame = 200;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        heap.tabled_in_as(4, true, frame, true);
        heap.queue_texture(4, true, false, frame);
        assert_eq!(slots(frame + TABLED_GRACE - 1), []);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // Read again in that frame, as before: it stays.
        heap.tabled_in_as(4, true, frame, false);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // With the re-read: out, and counted.
        let before = TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed);
        heap.tabled_in_as(4, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
        assert!(TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed) > before);
        assert!(!heap.texture_slot_queued(4));
        // A slot not queued: nothing to take out.
        heap.tabled_in_as(5, true, frame, true);
        heap.tabled_in_as(5, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
    }

    /// The slots due come in their order with what the queue knew of each
    /// (a slot uploaded whole and waiting for a look again), as asked slot
    /// by slot.
    #[test]
    fn the_slots_due_come_with_what_is_known_of_them() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(30 + i, 1, 0, false);
        }
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w31 = write(&q, 31);
        q.recheck(31, w31, 5, (0x2000, 4096), 9, 0, 2);
        let w32 = write(&q, 32);
        q.later(32, w32, 2, 4);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(100);
        assert_eq!(order, q.due(u64::MAX, 100));
        assert_eq!(known.len(), order.len());
        for (&(index, _), knew) in order.iter().zip(&known) {
            assert_eq!(*knew, q.checked(index));
        }
        assert_eq!(known.iter().filter(|k| k.is_some()).count(), 1);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(1);
        assert_eq!((order.len(), known.len()), (1, 1));
    }

    /// What the pass tells of several slots under one take of the lock ends
    /// as told slot by slot.
    #[test]
    fn slots_told_together_end_as_told_one_at_a_time() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        for heap in [&a, &b] {
            for i in 0..6 {
                heap.queue_texture(i, true, false, 10);
            }
        }
        let due = |heap: &HostHeap, at: u64| heap.texture_slots_due(at, 8).0;
        let handed = due(&a, u64::MAX);
        assert_eq!(handed, due(&b, u64::MAX));
        let w = |i: u32| handed.iter().find(|d| d.0 == i).unwrap().1;
        let what = [
            (0, Told::Done(None)),
            (1, Told::Done(Some((12, 4096)))),
            (2, Told::Recheck(14, (0x1000, 64), 7, 0, 10)),
            (3, Told::Later(10, 4)),
            (4, Told::Held(30)),
            // A write the queue does not hold any more: dropped.
            (5, Told::Done(None)),
        ];
        let mut told: Vec<_> = what.iter().map(|&(i, t)| (i, if i == 5 { 0 } else { w(i) }, 10, t)).collect();
        a.texture_slots_told(&mut told);
        assert!(told.is_empty());
        b.texture_slot_done(0, w(0), None);
        b.texture_slot_done(1, w(1), Some((12, 4096)));
        b.texture_slot_recheck(2, w(2), 14, (0x1000, 64), 7, 0, 10);
        b.texture_slot_later(3, w(3), 10, 4);
        b.texture_slot_held(4, w(4), 30);
        b.texture_slot_done(5, 0, None);
        for at in [10, 11, 12, 14, 30, u64::MAX] {
            assert_eq!(due(&a, at), due(&b, at), "due at {at}");
        }
        for i in 0..6 {
            assert_eq!(a.texture_slot_checked(i), b.texture_slot_checked(i));
            assert_eq!(a.texture_slot_mapped(i), b.texture_slot_mapped(i));
            assert_eq!(a.texture_slot_write(i).map(|w| w != 0), b.texture_slot_write(i).map(|w| w != 0));
        }
    }

    /// The queue's marks say which slots it holds, by the write of each
    /// entry: set by writes and memory made due, kept by looks, uploads in
    /// part and makes of a slot it holds, cleared when the slot leaves.
    #[test]
    fn the_texture_queue_marks_what_it_holds() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let mut q = TextureQueue::with_marks(marks.clone());
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        q.written(1, 1, 0, false);
        q.written(2, 1, 0, false);
        let w1 = write(&q, 1);
        assert_eq!(marks.get(1), Some(w1));
        // Made as it is held: the entry and its mark stay.
        q.written(1, 2, 0, true);
        assert_eq!(marks.get(1), Some(w1));
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(0));
        // Written again; a done of the old write changes nothing.
        q.written(1, 3, 0, false);
        let w1b = write(&q, 1);
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(w1b));
        // Made due by memory: the new write is marked.
        q.changed(1, 4, 5);
        assert_eq!(marks.get(1), Some(write(&q, 1)));
        assert_ne!(marks.get(1), Some(w1b));
        // Looks, uploads in part and looks again keep entry and mark.
        let w2 = write(&q, 2);
        q.later(2, w2, 4, 4);
        q.partly(2, w2, 6, 4096);
        q.recheck(2, w2, 8, (0x1000, 4096), 7, 0, 6);
        q.hold(2, w2, 9);
        assert_eq!(marks.get(2), Some(w2));
        q.remove(2);
        assert_eq!(marks.get(2), Some(0));
        assert!(q.take_out(1));
        assert!(!q.take_out(1));
        assert_eq!(marks.get(1), Some(0));
        // Past the marks: not known.
        assert_eq!(marks.get(32), None);
        // A queue made without marks works as one with them.
        let mut plain = TextureQueue::default();
        plain.written(40, 1, 0, false);
        assert!(plain.take_out(40));
    }

    /// Dense swap-remove, in-place overwrite, cold `checked` (both `print != 0`
    /// and `print == 0`) and `mapped` side maps, and lock-free `QueueMarks`
    /// shadows (`writes`, `has_held`) all stay strictly consistent.
    #[test]
    fn dense_texture_queue_invariants_and_cold_maps() {
        let marks = std::sync::Arc::new(QueueMarks::new(64));
        let mut q = TextureQueue::with_marks(marks.clone());
        let check_invariants = |q: &TextureQueue| {
            assert_eq!(q.entries.len(), q.by_slot.len());
            assert_eq!(q.marks.writes(), q.writes);
            assert_eq!(q.marks.has_held(), !q.held.is_empty());
            let mut checked_count = 0usize;
            let mut mapped_count = 0usize;
            for (pos, e) in q.entries.iter().enumerate() {
                assert_eq!(q.by_slot.get(&e.index), Some(&(pos as u32)));
                assert_eq!(q.marks.get(e.index), Some(e.write));
                if e.flags & FLAG_CHECKED != 0 {
                    checked_count += 1;
                    let c = q.checked.get(&e.index).expect("FLAG_CHECKED must be in checked map");
                    assert_ne!(c.2, 0);
                } else {
                    assert!(!q.checked.contains_key(&e.index));
                }
                if e.flags & FLAG_MAPPED != 0 {
                    mapped_count += 1;
                    let &m = q.mapped.get(&e.index).expect("FLAG_MAPPED must be in mapped map");
                    assert!(m >= 1);
                } else {
                    assert!(!q.mapped.contains_key(&e.index));
                }
            }
            assert_eq!(q.checked.len(), checked_count);
            assert_eq!(q.mapped.len(), mapped_count);
            for at in [0, 5, 10, 25, u64::MAX] {
                assert_eq!(q.due_and_census(at).1, q.census(at));
            }
        };

        for slot in [10u32, 20, 30, 40, 50] {
            q.written(slot, 1, 0, false);
        }
        check_invariants(&q);
        assert!(!marks.has_held());

        // `partly` sets FLAG_MAPPED; `recheck(print != 0)` clears FLAG_MAPPED and sets FLAG_CHECKED.
        let w10 = q.entry(10).unwrap().write;
        q.partly(10, w10, 6, 4096);
        assert_eq!(q.mapped(10), 4096);
        assert_eq!(q.checked(10), None);
        assert!(q.was_uploaded(10));
        check_invariants(&q);

        q.recheck(10, w10, 8, (0x1000, 4096), 0xabc, 1, 5);
        assert_eq!(q.mapped(10), 0);
        assert_eq!(q.checked(10), Some((0x1000, 4096, 0xabc, 1, 5)));
        check_invariants(&q);

        // A partial upload replaces the whole-upload recheck.
        q.partly_with(10, w10, 9, 8192, false);
        assert!(q.checked(10).is_some());
        q.partly_with(10, w10, 9, 8192, true);
        assert_eq!(q.mapped(10), 8192);
        assert_eq!(q.checked(10), None);
        let (due, known) = q.due_and_census(9).0.ordered(100);
        let pos = due.iter().position(|&(slot, _)| slot == 10).unwrap();
        assert_eq!(known[pos], None);
        check_invariants(&q);

        // In-place overwrite reuses slot position and clears both cold maps.
        let pos10 = q.by_slot[&10];
        q.written(10, 10, 10, false);
        assert_eq!(q.by_slot[&10], pos10);
        assert_eq!(q.mapped(10), 0);
        assert_eq!(q.checked(10), None);
        assert!(!q.was_uploaded(10));
        check_invariants(&q);

        // `recheck` with `print == 0` clears FLAG_CHECKED and removes from cold `checked` map.
        let w20 = q.entry(20).unwrap().write;
        q.recheck(20, w20, 12, (0x2000, 1024), 99, 0, 5);
        assert!(q.checked(20).is_some());
        q.later_with(20, w20, 12, 4, false);
        assert!(q.checked(20).is_some());
        q.later_with(20, w20, 12, 4, true);
        assert_eq!(q.checked(20), None);
        check_invariants(&q);
        q.recheck(20, w20, 13, (0x2000, 1024), 99, 0, 5);
        check_invariants(&q);
        q.recheck(20, w20, 14, (0x2000, 1024), 0, 1, 5);
        assert_eq!(q.checked(20), None);
        assert_eq!(q.entry(20).unwrap().flags & FLAG_CHECKED, 0);
        check_invariants(&q);

        // `hold` / `room` toggle `marks.has_held()`.
        let w30 = q.entry(30).unwrap().write;
        q.hold(30, w30, 100);
        assert!(marks.has_held());
        check_invariants(&q);
        assert_eq!(q.room(10), 1);
        assert!(!marks.has_held());
        check_invariants(&q);

        // `changed` overwrites in place, clears cold maps, and preserves min `due`.
        let w40 = q.entry(40).unwrap().write;
        q.partly(40, w40, 3, 2048);
        let pos40 = q.by_slot[&40];
        q.changed(40, 11, 20);
        assert_eq!(q.by_slot[&40], pos40);
        assert_eq!(q.entry(40).unwrap().due, 3);
        assert_eq!(q.mapped(40), 0);
        check_invariants(&q);

        // Swap-remove from front (moves last element into pos 0), middle, and back.
        let w50 = q.entry(50).unwrap().write;
        q.recheck(50, w50, 5, (0x5000, 512), 55, 0, 2);
        check_invariants(&q);
        assert!(q.take_out(10)); // front
        assert_eq!(marks.get(10), Some(0));
        check_invariants(&q);
        assert!(q.take_out(30)); // middle
        assert_eq!(marks.get(30), Some(0));
        check_invariants(&q);
        assert!(q.take_out(50)); // moved element with checked metadata
        assert_eq!(marks.get(50), Some(0));
        assert_eq!(q.checked(50), None);
        check_invariants(&q);
        assert!(q.take_out(40));
        assert!(q.take_out(20));
        assert!(!q.take_out(20));
        assert!(q.entries.is_empty());
        check_invariants(&q);
    }

    /// `Due::ordered` truncation matches a naive full-sort reference across
    /// `again.len() > max`, `fresh.len() > max`, mixed queues, and edge `max`.
    #[test]
    fn due_ordered_truncation_matches_full_sort() {
        let reference = |q: &TextureQueue, frame: u64, max: usize| -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
            let mut again: Vec<(u32, u64, Option<Checked>)> = Vec::new();
            let mut fresh: Vec<(u32, u64)> = Vec::new();
            for e in &q.entries {
                if e.due <= frame {
                    let mapped = e.flags & FLAG_MAPPED != 0;
                    if e.looks > 0 || mapped || e.flags & FLAG_SOON != 0 {
                        again.push((e.index, e.write, q.checked(e.index)));
                    } else {
                        fresh.push((e.index, e.write));
                    }
                }
            }
            again.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            fresh.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            let mut order: Vec<(u32, u64)> = again.iter().map(|&(i, w, _)| (i, w)).collect();
            let mut known: Vec<Option<Checked>> = again.iter().map(|a| a.2).collect();
            let (mut new, mut old) = (0, fresh.len());
            while new < old && order.len() < max {
                order.push(fresh[new]);
                new += 1;
                if new < old && order.len() < max {
                    old -= 1;
                    order.push(fresh[old]);
                }
            }
            order.truncate(max);
            known.resize(order.len(), None);
            (order, known)
        };

        // Mixed queue: 11 `again` (recheck, partly, later) + 17 `fresh`, scrambled write order.
        let mut mixed = TextureQueue::default();
        for i in 0..28u32 {
            mixed.written(100 + i, 1, 0, false);
        }
        // Rewrite a subset to scramble entry order vs write order.
        for i in [3u32, 19, 7, 25, 11, 0, 14] {
            mixed.written(100 + i, 2, 0, false);
        }
        for (k, i) in [0u32, 2, 5, 7, 9, 11, 13, 15, 17, 19, 21].into_iter().enumerate() {
            let slot = 100 + i;
            let w = mixed.entry(slot).unwrap().write;
            match k % 3 {
                0 => mixed.recheck(slot, w, 5, (0x1000 * (u64::from(i) + 1), 4096), u64::from(i) + 1, k as u8, 2),
                1 => mixed.partly(slot, w, 5, 1024 * (u64::from(i) + 1)),
                _ => mixed.later(slot, w, 3, 2),
            }
        }
        for max in 0..=32 {
            let got = mixed.due_and_census(20).0.ordered(max);
            let want = reference(&mixed, 20, max);
            assert_eq!(got, want, "mixed mismatch at max={max}");
        }

        // Pure fresh queue (`fresh.len() > max` for odd/even `max`, `max == 1`, etc.).
        let mut fresh_only = TextureQueue::default();
        for i in 0..23u32 {
            fresh_only.written(200 + ((i * 7) % 23), 1, 0, false);
        }
        for max in 0..=25 {
            let got = fresh_only.due_and_census(10).0.ordered(max);
            let want = reference(&fresh_only, 10, max);
            assert_eq!(got, want, "fresh-only mismatch at max={max}");
        }

        // Pure again queue (`again.len() > max`).
        let mut again_only = TextureQueue::default();
        for i in 0..15u32 {
            again_only.written(300 + i, 1, 0, false);
            let w = again_only.entry(300 + i).unwrap().write;
            again_only.recheck(300 + i, w, 4, (0x8000, 4096), u64::from(i) + 1, 0, 1);
        }
        for max in 0..=17 {
            let got = again_only.due_and_census(10).0.ordered(max);
            let want = reference(&again_only, 10, max);
            assert_eq!(got, want, "again-only mismatch at max={max}");
        }
    }

    /// `VICTORY_TEX_ORDER=1`: verifies the five-tier priority order
    /// (`urgent` -> `fresh` -> `tabled` -> `recheck` -> `away`), `FLAG_TABLED`
    /// transitions, `known` alignment, and census parity with legacy mode.
    #[test]
    fn tex_order_serves_urgent_and_fresh_before_tabled_recheck_and_away() {
        let mut q = TextureQueue::default();
        // Tier 4: unmapped (`away`), one with looks=2 and one with looks=1.
        q.written(1, 1, 0, false);
        let w1 = q.entry(1).unwrap().write;
        q.later(1, w1, 2, 16);
        q.later(1, w1, 4, 16); // looks = 2, due = 8
        q.written(2, 1, 0, false);
        let w2 = q.entry(2).unwrap().write;
        q.later(2, w2, 2, 16); // looks = 1, due = 3

        // Tier 3: whole-uploaded recheck (`FLAG_CHECKED`).
        q.written(3, 1, 0, false);
        let w3 = q.entry(3).unwrap().write;
        q.recheck(3, w3, 5, (0x1_0000, 4096), 0xdead_beef, 0, 1);

        // Tier 2: expired draw-table grace write (`due > frame` sets `FLAG_TABLED`).
        q.written(4, 2, 10, false);
        assert_ne!(q.entry(4).unwrap().flags & FLAG_TABLED, 0);

        // A tabled slot overwritten by a non-tabled write or `changed()` loses `FLAG_TABLED`.
        q.written(5, 2, 10, false);
        assert_ne!(q.entry(5).unwrap().flags & FLAG_TABLED, 0);
        q.changed(5, 3, 4);
        assert_eq!(q.entry(5).unwrap().flags & FLAG_TABLED, 0);

        // Tier 1: genuine fresh bindless writes (slot 5 from `changed`, plus 6 and 7).
        q.written(6, 3, 0, false);
        q.written(7, 4, 0, false);

        // Tier 0: fresh partial (`FLAG_MAPPED`, `looks == 0`) and `FLAG_SOON`.
        q.written(8, 2, 0, false);
        let w8 = q.entry(8).unwrap().write;
        q.partly(8, w8, 4, 4096);
        q.changed_soon(9, 4, 5);

        // A partial slot that checked and saw no more bytes (`looks > 0`) drops to Tier 4 (`away`).
        q.written(10, 2, 0, false);
        let w10 = q.entry(10).unwrap().write;
        q.partly(10, w10, 3, 4096);
        q.later(10, w10, 4, 16); // looks = 1, due = 5

        let (due_prio, census_prio) = q.due_and_census_with(20, true);
        let (due_leg, census_leg) = q.due_and_census_with(20, false);
        assert_eq!(census_prio, census_leg, "census counts must match legacy mode");

        let (order, known) = due_prio.ordered_with(32, true);
        let slots: Vec<u32> = order.iter().map(|&(s, _)| s).collect();
        // Tier 0: 9 (soon, newer write), 8 (partly looks=0)
        // Tier 1: 7, 6, 5 (fresh, 7:1 newest:oldest -> newest first for <=7 items)
        // Tier 2: 4 (tabled)
        // Tier 3: 3 (recheck, with Checked record)
        // Tier 4: 10 (looks=1, newer write), 2 (looks=1, older write), 1 (looks=2)
        assert_eq!(slots, vec![9, 8, 7, 6, 5, 4, 3, 10, 2, 1]);
        for (i, &(slot, _)) in order.iter().enumerate() {
            assert_eq!(known[i], q.checked(slot), "known mismatch at index {i} (slot {slot})");
        }
        assert!(known[6].is_some());

        // Legacy mode still places `again` (recheck/away/mapped/soon) before `fresh`.
        let (leg_order, leg_known) = due_leg.ordered_with(32, false);
        assert_eq!(leg_order.len(), order.len());
        for (i, &(slot, _)) in leg_order.iter().enumerate() {
            assert_eq!(leg_known[i], q.checked(slot), "legacy known mismatch at {i}");
        }
        // Under legacy mode, slot 3 (recheck) and slots 1,2,10 (away) come before fresh slot 7.
        let pos = |o: &[(u32, u64)], s: u32| o.iter().position(|&(x, _)| x == s).unwrap();
        assert!(pos(&leg_order, 3) < pos(&leg_order, 7));
        assert!(pos(&leg_order, 1) < pos(&leg_order, 7));
    }

    /// `VICTORY_TEX_ORDER=1` regression test (fails on `a245b0bb5`/`ee11fc41b`):
    /// a partial upload after `recheck` when `VICTORY_TEX_PARTIAL_FORGET` is off
    /// (`FLAG_MAPPED | FLAG_CHECKED`, `looks == 0`) stays in Tier 0 (`urgent`)
    /// ahead of `fresh` while preserving its `Checked` record in `known`.
    #[test]
    fn tex_order_partial_after_recheck_stays_tier0_urgent() {
        let mut q = TextureQueue::default();
        q.written(10, 1, 0, false);
        let w10 = q.entry(10).unwrap().write;
        q.recheck(10, w10, 4, (0x4_0000, 4096), 0xfeed_face, 0, 1);
        q.partly_with(10, w10, 5, 2048, false);
        assert_ne!(q.entry(10).unwrap().flags & FLAG_MAPPED, 0);
        assert_ne!(q.entry(10).unwrap().flags & FLAG_CHECKED, 0);

        q.written(20, 5, 0, false);
        q.written(21, 5, 0, false);

        let (due, _) = q.due_and_census_with(10, true);
        let (order, known) = due.ordered_with(10, true);
        let slots: Vec<u32> = order.iter().map(|&(s, _)| s).collect();
        assert_eq!(slots, vec![10, 21, 20], "partial-after-recheck must stay Tier 0 urgent ahead of fresh");
        assert_eq!(known[0], q.checked(10), "Checked record must remain aligned in known");
        assert_eq!(known[1], None);
        assert_eq!(known[2], None);
    }

    /// `VICTORY_TEX_ORDER=1` regression test (fails on `a245b0bb5`/`ee11fc41b`):
    /// a `changed_soon` slot whose memory was still absent (`later`, `looks > 0`)
    /// drops out of Tier 0 (`urgent`) into Tier 4 (`away`) instead of staying
    /// pinned ahead of fresh textures.
    #[test]
    fn tex_order_soon_slot_drops_to_away_after_later() {
        let mut q = TextureQueue::default();
        q.changed_soon(10, 1, 2);
        let w10 = q.entry(10).unwrap().write;
        q.later(10, w10, 2, 16); // looks = 1, still has FLAG_SOON
        q.written(20, 3, 0, false); // fresh
        q.written(30, 3, 11, false); // tabled

        let (due, _) = q.due_and_census_with(20, true);
        let (order, _) = due.ordered_with(10, true);
        let slots: Vec<u32> = order.iter().map(|&(s, _)| s).collect();
        assert_eq!(slots, vec![20, 30, 10], "unmapped FLAG_SOON slot with looks > 0 must drop to Tier 4 away");
    }

    /// `VICTORY_TEX_ORDER=1` regression test (fails on `a245b0bb5`/`ee11fc41b`):
    /// under a sustained fresh burst (`fresh.len() >> max` and simulated early
    /// time-cap truncation at 40 slots), Tier 2 (`tabled`) and Tier 3 (`recheck`)
    /// both make bounded progress instead of starving to zero.
    #[test]
    fn tex_order_prevents_tier2_tabled_and_tier3_recheck_starvation() {
        let mut q = TextureQueue::default();
        for i in 0..50u32 {
            q.written(i, 1, 0, false);
            let w = q.entry(i).unwrap().write;
            q.recheck(i, w, 5, (0x1000 * u64::from(i + 1), 4096), u64::from(i + 1), 1, 1);
        }
        for i in 100..150u32 {
            q.written(i, 2, 10, false); // Tier 2 tabled (older writes first: 100..149)
        }
        for i in 200..700u32 {
            q.written(i, 12, 0, false); // 500 Tier 1 fresh writes
        }

        // Case A: `max = 40 < fresh.len()` — truncation reserve must keep Tier 2 & Tier 3 non-empty.
        let (ord_small, known_small) = q.due_and_census_with(20, true).0.ordered_with(40, true);
        let n_fresh_a = ord_small.iter().filter(|&&(s, _)| (200..700).contains(&s)).count();
        let n_tabled_a = ord_small.iter().filter(|&&(s, _)| (100..150).contains(&s)).count();
        let n_recheck_a = ord_small.iter().filter(|&&(s, _)| s < 50).count();
        assert!(n_fresh_a >= 32, "fresh keeps >=80% share (got {n_fresh_a})");
        assert!(n_tabled_a >= 3, "Tier 2 tabled must not starve under max=40 (got {n_tabled_a})");
        assert!(n_recheck_a >= 1, "Tier 3 recheck must not starve under max=40 (got {n_recheck_a})");
        for (i, &(slot, _)) in ord_small.iter().enumerate() {
            assert_eq!(known_small[i], q.checked(slot));
        }

        // Case B: `max = 600` (all fit), pass stops early at slot 40 on time cap —
        // interleaving must already have served Tier 2 and Tier 3 within the first 40 slots.
        let (ord_full, _) = q.due_and_census_with(20, true).0.ordered_with(600, true);
        let first40 = &ord_full[..40];
        let n_tabled_b = first40.iter().filter(|&&(s, _)| (100..150).contains(&s)).count();
        let n_recheck_b = first40.iter().filter(|&&(s, _)| s < 50).count();
        assert!(n_tabled_b >= 3, "Tier 2 tabled must appear in first 40 slots (got {n_tabled_b})");
        assert!(n_recheck_b >= 1, "Tier 3 recheck must appear in first 40 slots (got {n_recheck_b})");

        // Case C: oldest Tier 2 entry (slot 100) is served in the top 16 tabled picks (7:1).
        let tabled_picked: Vec<u32> = ord_full.iter().map(|&(s, _)| s).filter(|s| (100..150).contains(s)).collect();
        assert_eq!(tabled_picked[7], 100, "oldest Tier 2 entry must advance every 8th tabled pick");
    }

    /// `VICTORY_TEX_ORDER=1` `Due::ordered_with(_, true)` truncation matches a
    /// naive full-sort reference across all `max` values and tier mixes.
    #[test]
    fn tex_order_truncation_matches_full_sort() {
        let reference = |q: &TextureQueue, frame: u64, max: usize| -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
            if max == 0 {
                return (Vec::new(), Vec::new());
            }
            let mut urgent: Vec<(u32, u64, Option<Checked>)> = Vec::new();
            let mut fresh: Vec<(u32, u64)> = Vec::new();
            let mut tabled: Vec<(u32, u64)> = Vec::new();
            let mut again: Vec<(u32, u64, Option<Checked>)> = Vec::new();
            let mut away: Vec<(u32, u64, Option<Checked>, u8)> = Vec::new();
            for e in &q.entries {
                if e.due <= frame {
                    let mapped = e.flags & FLAG_MAPPED != 0;
                    let checked = e.flags & FLAG_CHECKED != 0;
                    let soon = e.flags & FLAG_SOON != 0;
                    let c = q.checked(e.index);
                    if (soon || mapped) && e.looks == 0 {
                        urgent.push((e.index, e.write, c));
                    } else if checked && !mapped {
                        again.push((e.index, e.write, c));
                    } else if e.looks == 0 && !mapped {
                        if e.flags & FLAG_TABLED != 0 {
                            tabled.push((e.index, e.write));
                        } else {
                            fresh.push((e.index, e.write));
                        }
                    } else {
                        away.push((e.index, e.write, c, e.looks));
                    }
                }
            }
            urgent.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            fresh.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            tabled.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            again.sort_unstable_by_key(|e| std::cmp::Reverse(e.1));
            away.sort_unstable_by_key(|e| (e.3, std::cmp::Reverse(e.1)));

            let urgent_n = urgent.len().min(max);
            let rem = max - urgent_n;
            let tabled_floor = tabled.len().min(rem / 10);
            let recheck_floor = again.len().min(rem / 20);
            let fresh_n = fresh.len().min(rem - tabled_floor - recheck_floor);
            let rem = rem - fresh_n;
            let tabled_n = tabled.len().min(rem - recheck_floor);
            let rem = rem - tabled_n;
            let again_n = again.len().min(rem);
            let away_n = away.len().min(rem - again_n);

            let ref_interleave = |sorted_desc: &[(u32, u64)], need: usize| -> Vec<(u32, u64)> {
                let take = sorted_desc.len().min(need);
                if take == 0 {
                    return Vec::new();
                }
                let bot_n = take / 8;
                let top_n = take - bot_n;
                let top = &sorted_desc[..top_n];
                let mut bot: Vec<(u32, u64)> = sorted_desc[sorted_desc.len() - bot_n..].to_vec();
                bot.reverse();
                let mut out = Vec::with_capacity(take);
                let (mut ti, mut bi) = (0, 0);
                while ti < top_n || bi < bot_n {
                    let k = (top_n - ti).min(7);
                    out.extend_from_slice(&top[ti..ti + k]);
                    ti += k;
                    if bi < bot_n {
                        out.push(bot[bi]);
                        bi += 1;
                    }
                }
                out
            };

            let fresh_ord = ref_interleave(&fresh, fresh_n);
            let tabled_ord = ref_interleave(&tabled, tabled_n);
            let again_s = &again[..again_n];
            let away_s = &away[..away_n];

            let mut order: Vec<(u32, u64)> = Vec::new();
            let mut known: Vec<Option<Checked>> = Vec::new();
            for &(i, w, c) in &urgent[..urgent_n] {
                order.push((i, w));
                known.push(c);
            }
            let (mut fi, mut ti, mut ai) = (0, 0, 0);
            let mut round = 0;
            while fi < fresh_ord.len() {
                let k = (fresh_ord.len() - fi).min(8);
                for &x in &fresh_ord[fi..fi + k] {
                    order.push(x);
                    known.push(None);
                }
                fi += k;
                if ti < tabled_ord.len() {
                    order.push(tabled_ord[ti]);
                    known.push(None);
                    ti += 1;
                }
                if round % 2 == 1 && ai < again_s.len() {
                    let (i, w, c) = again_s[ai];
                    order.push((i, w));
                    known.push(c);
                    ai += 1;
                }
                round += 1;
            }
            while ti < tabled_ord.len() {
                let k = (tabled_ord.len() - ti).min(16);
                for &x in &tabled_ord[ti..ti + k] {
                    order.push(x);
                    known.push(None);
                }
                ti += k;
                if ai < again_s.len() {
                    let (i, w, c) = again_s[ai];
                    order.push((i, w));
                    known.push(c);
                    ai += 1;
                }
            }
            for &(i, w, c) in &again_s[ai..] {
                order.push((i, w));
                known.push(c);
            }
            for &(i, w, c, _) in away_s {
                order.push((i, w));
                known.push(c);
            }
            (order, known)
        };

        let mut mixed = TextureQueue::default();
        for i in 0..45u32 {
            let due = if i % 5 == 0 { 10 } else { 0 }; // mix of tabled and fresh
            mixed.written(100 + i, 1, due, false);
        }
        for i in [5u32, 22, 11, 31, 3, 18, 29] {
            mixed.written(100 + i, 2, 0, false);
        }
        for i in [1u32, 8, 15, 24, 33, 41] {
            let s = 100 + i;
            let w = mixed.entry(s).unwrap().write;
            mixed.recheck(s, w, 4, (0x2000 * u64::from(i), 4096), u64::from(i) + 10, 0, 1);
        }
        // Partial after recheck with forget=false (tests Tier 0 Checked preservation).
        let w41 = mixed.entry(141).unwrap().write;
        mixed.partly_with(141, w41, 4, 2048, false);
        for i in [2u32, 9, 16, 25] {
            let s = 100 + i;
            let w = mixed.entry(s).unwrap().write;
            mixed.partly(s, w, 4, 2048);
        }
        for (k, i) in [4u32, 12, 19, 26, 34].into_iter().enumerate() {
            let s = 100 + i;
            let w = mixed.entry(s).unwrap().write;
            for step in 0..=(k % 3) {
                mixed.later(s, w, 2 + step as u64, 8);
            }
        }
        mixed.changed_soon(144, 3, 4);
        mixed.changed_soon(143, 3, 4);
        // One `changed_soon` slot that then fails via `later` (must drop to Tier 4 away).
        let w143 = mixed.entry(143).unwrap().write;
        mixed.later(143, w143, 4, 8);

        for max in 0..=50 {
            let got = mixed.due_and_census_with(20, true).0.ordered_with(max, true);
            let want = reference(&mixed, 20, max);
            assert_eq!(got, want, "prioritized mixed mismatch at max={max}");
        }

        // Pure fresh queue (`fresh.len() = 25`), exercising 7:1 truncation across all `max`.
        let mut fresh_only = TextureQueue::default();
        for i in 0..25u32 {
            fresh_only.written(200 + ((i * 11) % 25), 1, 0, false);
        }
        for max in 0..=28 {
            let got = fresh_only.due_and_census_with(10, true).0.ordered_with(max, true);
            let want = reference(&fresh_only, 10, max);
            assert_eq!(got, want, "prioritized fresh-only mismatch at max={max}");
        }
    }

    /// Under a burst of rechecks and unmapped polls (the v2.1 world-entry and
    /// turn failure mode), `VICTORY_TEX_ORDER=1` serves all fresh bindless slots
    /// ahead of the burst while keeping bounded Tier-2/Tier-3 interleaving.
    #[test]
    fn tex_order_prevents_fresh_starvation_behind_recheck_and_away_burst() {
        let mut q = TextureQueue::default();
        // 200 whole-uploaded rechecks + 200 unmapped polls + 50 expired tabled slots.
        for i in 0..200u32 {
            q.written(i, 1, 0, false);
            let w = q.entry(i).unwrap().write;
            q.recheck(i, w, 5, (0x1000 * u64::from(i + 1), 4096), u64::from(i + 1), 0, 1);
        }
        for i in 200..400u32 {
            q.written(i, 1, 0, false);
            let w = q.entry(i).unwrap().write;
            q.later(i, w, 2, 16);
        }
        for i in 400..450u32 {
            q.written(i, 1, 9, false); // tabled grace
        }
        // 16 genuine fresh bindless textures just written for the current frame.
        for i in 500..516u32 {
            q.written(i, 10, 0, false);
        }

        let (leg_order, _) = q.due_and_census_with(20, false).0.ordered_with(20, false);
        let leg_fresh = leg_order.iter().filter(|&&(s, _)| (500..516).contains(&s)).count();
        assert_eq!(leg_fresh, 0, "legacy order starves fresh slots behind 400 again entries");

        let (prio_order, prio_known) = q.due_and_census_with(20, true).0.ordered_with(20, true);
        let prio_slots: Vec<u32> = prio_order.iter().map(|&(s, _)| s).collect();
        // Round 0: 8 fresh (515..509 + 500) + 1 tabled (449)
        // Round 1: 8 fresh (508..501) + 1 tabled (448) + 1 recheck (199)
        // Remaining: 1 tabled (447); zero unmapped `away` polls steal the budget.
        assert_eq!(prio_slots[..8], [515, 514, 513, 512, 511, 510, 509, 500]);
        assert_eq!(prio_slots[8], 449);
        assert_eq!(prio_slots[9..17], [508, 507, 506, 505, 504, 503, 502, 501]);
        assert_eq!(prio_slots[17], 448);
        assert_eq!(prio_slots[18], 199);
        assert_eq!(prio_slots[19], 447);
        assert!(prio_known[18].is_some());
        assert!(prio_slots.iter().all(|s| !(200..400).contains(s)));
    }

    /// CPU microbenchmark for `VICTORY_TEX_ORDER=1`
    /// (`cargo test --release -p victory-gpu --lib bench_tex_order_queue_and_pass_cpu -- --ignored --nocapture`):
    /// measures `collect_due_and_census` + `Due::ordered` latency and first-400
    /// tier mix on a realistic `v21rc2` 21.4k-entry burst queue.
    #[test]
    #[ignore]
    fn bench_tex_order_queue_and_pass_cpu() {
        let mut q = TextureQueue::default();
        let mut slot = 0u32;
        for i in 0..18_000u32 {
            q.written(slot, 1, 0, false);
            let w = q.entry(slot).unwrap().write;
            let due = if i % 10 == 0 { 50 } else { 200 };
            q.recheck(slot, w, due, (0x1000 * u64::from(slot + 1), 4096), u64::from(slot + 1), 0, 1);
            slot += 1;
        }
        let away_lo = slot;
        for i in 0..2_500u32 {
            q.written(slot, 1, 0, false);
            let w = q.entry(slot).unwrap().write;
            q.later(slot, w, if i % 3 == 0 { 49 } else { 150 }, 64);
            slot += 1;
        }
        let tabled_lo = slot;
        for _ in 0..400u32 {
            q.written(slot, 42, 50, false);
            slot += 1;
        }
        let fresh_lo = slot;
        for _ in 0..500u32 {
            q.written(slot, 50, 0, false);
            slot += 1;
        }

        let iters = 200u32;
        let run = |prio: bool| -> (f64, f64, [usize; 4]) {
            let mut scan_ns = 0u128;
            let mut sort_ns = 0u128;
            let mut mix = [0usize; 4]; // [fresh, tabled, recheck, away]
            for _ in 0..iters {
                let mut due = Due::with_capacity([4096, 1024, 2048, 64, 512, 1024], prio);
                let t0 = std::time::Instant::now();
                let _ = q.collect_due_and_census_mode(50, &mut due, false, prio);
                let t1 = std::time::Instant::now();
                let (ord, _) = due.ordered_with(4096, prio);
                let t2 = std::time::Instant::now();
                scan_ns += t1.duration_since(t0).as_nanos();
                sort_ns += t2.duration_since(t1).as_nanos();
                mix = [0; 4];
                for &(s, _) in ord.iter().take(400) {
                    if s >= fresh_lo {
                        mix[0] += 1;
                    } else if s >= tabled_lo {
                        mix[1] += 1;
                    } else if s >= away_lo {
                        mix[3] += 1;
                    } else {
                        mix[2] += 1;
                    }
                }
            }
            (scan_ns as f64 / f64::from(iters) / 1e3, sort_ns as f64 / f64::from(iters) / 1e3, mix)
        };

        let (leg_scan, leg_sort, leg_mix) = run(false);
        let (prio_scan, prio_sort, prio_mix) = run(true);
        println!(
            "LEGACY (21.4k entries):    scan={leg_scan:.1} us, sort={leg_sort:.1} us, total={:.1} us | first-400 fresh/tabled/recheck/away = {}/{}/{}/{}",
            leg_scan + leg_sort, leg_mix[0], leg_mix[1], leg_mix[2], leg_mix[3]
        );
        println!(
            "TEX_ORDER (21.4k entries): scan={prio_scan:.1} us, sort={prio_sort:.1} us, total={:.1} us | first-400 fresh/tabled/recheck/away = {}/{}/{}/{}",
            prio_scan + prio_sort, prio_mix[0], prio_mix[1], prio_mix[2], prio_mix[3]
        );
        assert_eq!(leg_mix[0], 0);
        assert!(prio_mix[0] >= 330);
        assert!(prio_mix[1] >= 40);
        assert!(prio_mix[2] >= 20);
        assert_eq!(prio_mix[3], 0);
    }

    /// `QueueBatch` safety: a deferred `RemoveIf` with a stale write number
    /// never removes a newer concurrent write, and batched `Write`/`RemoveIf`
    /// sequences match unbatched updates identically.
    #[test]
    fn queue_batch_remove_if_never_clobbers_newer_write_and_matches_unbatched() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let mut q = TextureQueue::with_marks(marks.clone());
        for slot in 1..=5u32 {
            q.written(slot, 10, 0, false);
        }
        let w2_old = marks.get(2).unwrap();
        let w3_cur = marks.get(3).unwrap();
        let w4_cur = marks.get(4).unwrap();

        // Concurrent newer write on slot 2 before the batch flushes.
        q.written(2, 11, 0, false);
        let w2_new = marks.get(2).unwrap();
        assert_ne!(w2_new, w2_old);

        let mut batch = QueueBatch::default();
        for op in [
            QueueOp::RemoveIf { index: 2, state: 0, write: w2_old, frame: 12 },
            QueueOp::RemoveIf { index: 3, state: 0, write: w3_cur, frame: 12 },
            QueueOp::Write { index: 4, state: 1, frame: 12, due: 0, seen: true },
            QueueOp::Write { index: 6, state: 1, frame: 12, due: 15, seen: false },
        ] {
            batch.note_seen(op.index());
            batch.ops.push(op);
        }
        assert!(batch.has_slot(2) && batch.has_slot(6) && !batch.has_slot(7));
        batch.apply(&mut q, &[]);
        assert!(batch.ops.is_empty() && batch.seen_bits == [0; 4]);

        // Slot 2 survived because `w2_old != w2_new`; slot 3 was removed;
        // slot 4 kept its original write (`seen = true`); slot 6 was inserted.
        assert_eq!(marks.get(2), Some(w2_new));
        assert_eq!(marks.get(3), Some(0));
        assert_eq!(q.entry(3), None);
        assert_eq!(marks.get(4), Some(w4_cur));
        assert_eq!(q.entry(6).map(|e| e.due), Some(15));

        // Full batched vs unbatched parity through `HostHeap::queue_texture_inner`
        // across > `QueueBatch::LIMIT` ops including same-slot transitions.
        let (Some(a), Some(b)) = (HostHeap::new(false, 128), HostHeap::new(false, 128)) else {
            return; // no host GPU
        };
        let mut heap_batch = QueueBatch::default();
        for i in 0..100u32 {
            let slot = i % 80;
            let texture = i % 5 != 0;
            let seen = i % 7 == 0;
            let frame = 50 + u64::from(i / 20);
            a.queue_texture_inner(slot, texture, seen, frame, Some(&mut heap_batch));
            b.queue_texture_inner(slot, texture, seen, frame, None);
        }
        // Same-slot Write -> Remove -> Write within a single un-flushed batch.
        for &(slot, texture, seen) in &[
            (5u32, true, false),
            (5, false, false),
            (6, true, false),
            (6, true, true),
            (6, false, false),
            (6, true, false),
        ] {
            a.queue_texture_inner(slot, texture, seen, 60, Some(&mut heap_batch));
            b.queue_texture_inner(slot, texture, seen, 60, None);
        }
        heap_batch.flush(&a);

        for at in [50, 60, 100, u64::MAX] {
            let (oa, ka, ca) = a.texture_slots_due_known(at, 200);
            let (ob, kb, cb) = b.texture_slots_due_known(at, 200);
            assert_eq!(oa, ob, "order mismatch at frame {at}");
            assert_eq!(ka, kb, "known mismatch at frame {at}");
            assert_eq!(ca, cb, "census mismatch at frame {at}");
        }
        assert_eq!(a.texture_news().0, b.texture_news().0);
        for slot in 0..80u32 {
            assert_eq!(a.texture_slot_write(slot), b.texture_slot_write(slot));
        }
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50, true);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).unwrap();
        let after_alloc = a.free.load(std::sync::atomic::Ordering::Relaxed);
        a.release(b.id(), first, 2, true);
        assert_eq!(
            a.free.load(std::sync::atomic::Ordering::Relaxed),
            after_alloc,
            "releasing with another heap's identity must not free slots"
        );
        a.release(a.id(), first, 2, true);
        assert_eq!(a.free.load(std::sync::atomic::Ordering::Relaxed), after_alloc + 2);
    }

    #[test]
    fn releasing_dynamic_slots_removes_only_their_resource_owners() {
        let (Some(host), Some(heap)) = (host(), HostHeap::new(false, 4)) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let (buffer, _) = host.upload_buffer(256).expect("upload buffer");
        let first = heap.dynamic(2).expect("two dynamic slots");
        for slot in [0, first, first + 1] {
            heap.keep_ref(slot, Some(&buffer));
            assert!(heap.kept_in(slot).is_some());
        }

        heap.release(heap.id().wrapping_add(1), first, 1, true);
        assert!(heap.kept_in(first).is_some());
        heap.release(heap.id(), first, 1, true);
        assert!(heap.kept_in(first).is_none());

        heap.release(heap.id(), first, 1, true);
        assert!(heap.kept_in(0).is_some());
        assert!(heap.kept_in(first + 1).is_some());
        heap.release(heap.id(), first + 1, 1, true);
        assert!(heap.kept_in(first + 1).is_none());

        let attached = heap.dynamic(1).expect("a dynamic slot");
        heap.keep_ref(attached, Some(&buffer));
        heap.release(heap.id(), attached, 1, false);
        assert!(heap.kept_in(attached).is_some());
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(heap.id(), left, 2, true);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(heap.id(), left, 2, true);
        heap.release(heap.id(), right, 2, true);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(heap.id(), first, 1, true);
        let last = first + heap.dynamic - 1;
        heap.release(heap.id(), last, 1, true);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn batched_listed_tables_match_immediate_copies_on_the_card() {
        use crate::indirect::tests::WarpHarness;
        use windows::core::s;

        if host().is_none() {
            eprintln!("no host device for descriptor readback");
            return;
        }
        let mut heap = HostHeap::new_with(false, 4, Some(4095), Some(128)).unwrap();
        // Reserve a small twin region for the fixture even on portable heaps.
        heap.raw = 2048;
        heap.twins = (0..128).map(|_| false.into()).collect();
        let mut h = WarpHarness::on(false).expect("hardware descriptor fixture");
        let shader = r#"
            Buffer<uint> primary : register(t0);
            ByteAddressBuffer twin : register(t1);
            RWByteAddressBuffer result : register(u0);
            [RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), UAV(u0)")]
            [numthreads(1,1,1)] void main() {
                uint elements, bytes;
                primary.GetDimensions(elements);
                twin.GetDimensions(bytes);
                result.Store2(0, uint2(elements, bytes));
            }
        "#;
        let code = crate::host::compile(shader, s!("main"), s!("cs_5_1")).unwrap();
        let memory = vec![0u64; 2048];
        let address = (memory.as_ptr() as u64).next_multiple_of(4096);
        let mut counts = crate::cpu_counts::Table::default();
        let mut batch = TableBatch::default();
        // SAFETY: on the host adapter, live descriptors and buffers through
        // submit_and_wait. Read the shader's output only after its fence.
        unsafe {
            assert_eq!(h.device.GetAdapterLuid().LowPart, host().unwrap().device.GetAdapterLuid().LowPart);
            let root: ID3D12RootSignature = h.device.CreateRootSignature(0, &code).unwrap();
            let mut pipeline = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = h.device.CreateComputePipelineState(&pipeline).unwrap();
            std::mem::ManuallyDrop::drop(&mut pipeline.pRootSignature);
            let output = h.default_uav(4096);
            let readback = host().unwrap().read_back_buffer(4096).unwrap();
            let gpu = output.GetGPUVirtualAddress();
            for n in [1u32, 2, 17] {
                let first = heap.dynamic(n * 2).unwrap();
                for k in 0..n {
                    let resource = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
                    let mut desc = [0u32; 16];
                    desc[..7].copy_from_slice(&[42, 1, 5768, 0, 0, 0, 4 * (k + 1)]);
                    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
                    let mut record = [0u32; 8];
                    crate::descriptor::record(record.as_mut_ptr() as u64, View::Placed(false, resource, desc));
                    let words = [record[0], record[1], record[2]];
                    heap.make_listed(9821, words, first + k, None, &mut counts).unwrap();
                    heap.make_listed(9821, words, first + n + k, Some(&mut batch), &mut counts).unwrap();
                    let old_slot = heap.dynamic(1).unwrap();
                    heap.make_listed(9821, words, old_slot, None, &mut counts).unwrap();
                    heap.release(heap.id(), old_slot, 1, true);
                    assert!(heap.kept_in(old_slot).is_none());
                    assert!(heap.twins[(first + k) as usize].load(std::sync::atomic::Ordering::Relaxed));
                }
                assert_eq!(batch.sources.len(), 2 * n as usize);
                batch.flush(&mut counts);
                h.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                h.list.SetComputeRootSignature(&root);
                h.list.SetPipelineState(&pso);
                for k in 0..2 * n {
                    h.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(first + k));
                    h.list.SetComputeRootDescriptorTable(1, heap.gpu_handle(heap.raw + first + k));
                    h.list.SetComputeRootUnorderedAccessView(2, gpu + u64::from(k) * 8);
                    h.list.Dispatch(1, 1, 1);
                }
                h.list.ResourceBarrier(&[crate::host::transition(
                    &output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                h.list.CopyBufferRegion(&readback, 0, &output, 0, u64::from(n) * 16);
                h.list.ResourceBarrier(&[crate::host::transition(
                    &output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON,
                )]);
                h.submit_and_wait();
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let got = std::slice::from_raw_parts(mapped.cast::<[u32; 2]>(), 2 * n as usize);
                let expected: Vec<_> = (0..n).map(|k| [4 * (k + 1), 16 * (k + 1)]).collect();
                assert_eq!(&got[..n as usize], expected);
                assert_eq!(&got[n as usize..], expected);
                readback.Unmap(0, None);
                heap.release(heap.id(), first, 2 * n, true);
            }
        }
    }

    #[test]
    fn dynamic_slots_populate_and_clear_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate strides table");
        };
        let read_stride = |slot: u32| -> u32 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            unsafe { *(data as *const u32).add(slot as usize) }
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed_typed = |uav: bool, dxgi_fmt: u32, elems: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // [format, dim=1 (buffer), mapping/pad, ..., num_elements @6, stride @7, flags @8]
            let words = if uav {
                [dxgi_fmt, 1, 0, 0, elems, 0, 0, 0, 0, 0]
            } else {
                [dxgi_fmt, 1, 5768, 0, 0, 0, elems, 0, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(uav, resource, desc)
        };

        let s0 = heap.dynamic(4).unwrap();
        // R16G16B16A16_UINT (12): 8 bytes + VIEW_INTEGER
        let u16x4 = placed_typed(true, 12, 64);
        heap.make_at(s0, &u16x4);
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);

        // R16_SINT (59): 2 bytes + VIEW_INTEGER | VIEW_SIGNED
        let s16 = placed_typed(false, 59, 64);
        heap.make_at(s0 + 1, &s16);
        assert_eq!(read_stride(s0 + 1), 2 | VIEW_INTEGER | VIEW_SIGNED);

        // R16G16B16A16_FLOAT (10): 8 bytes, no integer bits
        let f16x4 = placed_typed(true, 10, 64);
        heap.make_at(s0 + 2, &f16x4);
        assert_eq!(read_stride(s0 + 2), 8);

        // Clearing / nulling / raw views overwrite stale bits cleanly.
        heap.make_null(s0);
        assert_eq!(read_stride(s0), 0);
        heap.null_raw_at(s0 + 1);
        assert_eq!(read_stride(s0 + 1), 0);
        heap.null_raw_uav_at(s0 + 2);
        assert_eq!(read_stride(s0 + 2), 0);

        // `make_listed` (both cold creation and cached copy hit) must populate strides.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u16x4);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        assert!(heap.make_listed(0x1234, rec, s0, None, &mut Default::default()).is_some());
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);
        heap.make_null(s0 + 3);
        assert_eq!(read_stride(s0 + 3), 0);
        assert!(heap.make_listed(0x1234, rec, s0 + 3, None, &mut Default::default()).is_some());
        assert_eq!(read_stride(s0 + 3), 8 | VIEW_INTEGER);
    }

    /// Write marks: every writer of a heap slot writes the slot's mark
    /// entry in the heap's table, the sink's for all but an unordered access
    /// view of a copy with marks; a twin (from `raw` on) its own, through
    /// `make_at` and through a list's views (`make_listed`), each from the
    /// final descriptor made. The table has an entry per descriptor and the
    /// sink's after them.
    #[test]
    fn every_writer_of_a_slot_writes_its_mark_entry() {
        use crate::write_marks::mark_entry;
        use victory_shader::emit::MARK_SINK_ENTRY as SINK;
        let (Some(host_), Some(heap)) = (host(), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        let heap = heap.with_mark_views();
        let Some(table) = heap.mark_views() else {
            panic!("a table of marks for a view heap");
        };
        assert_eq!(table.last(), heap.size, "an entry per descriptor, then the sink's");
        assert_eq!(table.read(heap.size), SINK);
        let s0 = heap.dynamic(4).unwrap();
        assert_eq!(table.read(s0), SINK, "all the sink's at first");
        let buffer = host_.uav_buffer(1 << 16).unwrap();
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let marked = [123, 0x40 | 1 << 16];
        // Each writer of the slot after a root UAV's view with an entry.
        let writers: [(&str, &dyn Fn()); 5] = [
            ("null unordered", &|| heap.null_raw_uav_at(s0)),
            ("raw", &|| heap.raw_at(s0, &buffer, 0, 1024)),
            ("null raw", &|| heap.null_raw_at(s0)),
            ("null", &|| heap.make_null(s0)),
            ("constant", &|| heap.constant_at(s0, &buffer, gpu, 256)),
        ];
        for (name, write) in writers {
            heap.raw_uav_at(s0, &buffer, 0, 1024, marked);
            assert_eq!(table.read(s0), marked, "a root UAV's view, before {name}");
            write();
            assert_eq!(table.read(s0), SINK, "{name}");
            if heap.raw != 0 {
                assert_eq!(table.read(heap.raw + s0), SINK, "{name}: its twin");
            }
        }
        // Views of a copy with marks, as the title places them.
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed = |format: u32, at: u64| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&[format, 1, 0, 0, 64, 0, 0, 0, 0, 0]);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(true, resource, desc)
        };
        let with_marks = |view: &View| {
            let (copy, address, _) = buffer_copy(view).expect("a copy of the view's memory");
            if copy.mark_base().is_none() {
                copy.marks.store(77, std::sync::atomic::Ordering::Relaxed);
            }
            (copy, address)
        };
        // R32_UINT on 16 bytes: elements of 4, the twin from the same byte.
        let u32s = placed(42, addr);
        let (copy, address) = with_marks(&u32s);
        let main = mark_entry(Some(&*copy), copy.gpu(address), 4);
        let twin = mark_entry(Some(&*copy), copy.gpu(address), 1);
        assert_ne!(main, SINK);
        assert_ne!(main, twin, "the twin is raw");
        heap.make_at(s0 + 1, &u32s);
        assert_eq!(table.read(s0 + 1), main, "made at the slot");
        assert_eq!(table.read(s0 + 1)[1] >> 16, 4, "a typed view's entry: the host format's bytes");
        let twins = heap.raw != 0 && heap.twins.get(s0 as usize + 3).is_some();
        if twins {
            assert_eq!(table.read(heap.raw + s0 + 1), twin, "its twin");
        }
        // The same through a list's views, made and then found again.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u32s);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        for at in [s0 + 2, s0 + 3] {
            assert!(heap.make_listed(0x5678, rec, at, None, &mut Default::default()).is_some());
            assert_eq!(table.read(at), main, "a list's view at {at}");
            assert_eq!(table.read(at)[1] >> 16, 4, "copied in from the list's views");
            if twins {
                assert_eq!(table.read(heap.raw + at), twin, "a list's view's twin at {at}");
            }
        }
        // R16_UINT 2 bytes past 16: the twin begins on 16 and is moved by 2
        // where the card's descriptors allow (else it reads nothing).
        let u16s = placed(57, addr + 2);
        let (copy16, address16) = with_marks(&u16s);
        let main16 = mark_entry(Some(&*copy16), copy16.gpu(address16), 2);
        let twin16 = mark_entry(Some(&*copy16), copy16.gpu(address16), 1);
        heap.make_at(s0 + 1, &u16s);
        assert_eq!(table.read(s0 + 1), main16, "a view not on 16 bytes");
        assert_eq!(table.read(s0 + 1)[1] >> 16, 2, "a typed view's entry: the host format's bytes");
        if twins {
            let shown = table.read(heap.raw + s0 + 1);
            assert!(shown == twin16 || shown == SINK, "its twin, moved or null: {shown:?}");
        }
        // Made null again: the sink's, twin and all.
        heap.make_null(s0 + 1);
        assert_eq!(table.read(s0 + 1), SINK);
        if twins {
            assert_eq!(table.read(heap.raw + s0 + 1), SINK);
        }
        copy.marks.store(0, std::sync::atomic::Ordering::Relaxed);
        copy16.marks.store(0, std::sync::atomic::Ordering::Relaxed);
        heap.release(heap.id(), s0, 4, true);
        drop(memory);
    }

    /// Regression test for the `null < PORTABLE_VIEWS` off-by-one bug: on
    /// NVIDIA `probe_view_limit` sets `null = PORTABLE_VIEWS - 1 = 999_999`.
    #[test]
    fn dynamic_slots_for_portable_and_uncapped_hosts() {
        let nvidia_null = PORTABLE_VIEWS - 1;
        assert_eq!(dynamic_slots_for(1_000_000, nvidia_null, None), (DYNAMIC, false));
        assert_eq!(dynamic_slots_for(1_048_576, nvidia_null, None), (DYNAMIC, false));
        assert_eq!(dynamic_slots_for(1_000_000, nvidia_null, Some(393_216)), (393_216, false));
        assert_eq!(dynamic_slots_for(1_000_000, nvidia_null, Some(524_288)), (524_288, false));
        assert_eq!(
            dynamic_slots_for(1_000_000, nvidia_null, Some(900_000)),
            (PORTABLE_DYNAMIC_CAP, true)
        );
        assert_eq!(dynamic_slots_for(600_000, nvidia_null, None), (399_998, false));
        assert_eq!(dynamic_slots_for(4, nvidia_null, None), (PORTABLE_DYNAMIC_CAP, false));

        let amd_null = UNCAPPED_VIEWS - 1;
        assert_eq!(dynamic_slots_for(1_000_000, amd_null, None), (DYNAMIC << 2, false));
        assert_eq!(dynamic_slots_for(1_000_000, amd_null, Some(524_288)), (524_288, false));

        assert_eq!(dynamic_slots_for(4, 0, None), (DYNAMIC, false));
        assert_eq!(dynamic_slots_for(4, 0, Some(393_216)), (393_216, false));
    }

    /// End-to-end `HostHeap` creation regression test under the NVIDIA
    /// `PORTABLE_VIEWS` cap (`null == 999_999`).
    #[test]
    fn host_heap_honors_dynamic_slots_within_portable_views_cap() {
        let nvidia_null = PORTABLE_VIEWS - 1;
        let Some(default_heap) = HostHeap::new_with(false, 1_000_000, Some(nvidia_null), None)
        else {
            return;
        };
        // SAFETY: live heap query.
        assert_eq!(unsafe { default_heap.heap.GetDesc().NumDescriptors }, PORTABLE_VIEWS);
        assert_eq!(default_heap.dynamic, DYNAMIC);
        assert_eq!(default_heap.count, nvidia_null - DYNAMIC);

        let raised = HostHeap::new_with(false, 1_000_000, Some(nvidia_null), Some(393_216))
            .expect("PORTABLE_VIEWS heap with 393,216 dynamic slots");
        // SAFETY: live heap query.
        assert_eq!(unsafe { raised.heap.GetDesc().NumDescriptors }, PORTABLE_VIEWS);
        assert_eq!(raised.dynamic, 393_216);
        assert_eq!(raised.count, nvidia_null - 393_216);
        assert_eq!(raised.dynamic(393_216), Some(raised.count));
        assert_eq!(raised.dynamic(1), None);

        let capped = HostHeap::new_with(false, 1_000_000, Some(nvidia_null), Some(900_000))
            .expect("PORTABLE_VIEWS heap with capped dynamic slots");
        assert_eq!(capped.dynamic, PORTABLE_DYNAMIC_CAP);
        assert_eq!(capped.count, nvidia_null - PORTABLE_DYNAMIC_CAP);
        assert_eq!(capped.dynamic(PORTABLE_DYNAMIC_CAP), Some(capped.count));
    }

    /// Subprocess regression test running real `HostHeap::new(false, 1_000_000)`
    /// with `VICTORY_DYNAMIC_SLOTS=393216` in the environment.
    #[test]
    fn host_heap_new_honors_env_dynamic_slots_on_host_device() {
        const CHILD: &str = "VICTORY_TEST_DYNAMIC_SLOTS_CHILD";
        if std::env::var_os(CHILD).is_some() {
            if let Some(heap) = HostHeap::new(false, 1_000_000) {
                println!("\nheap-dynamic={} heap-count={}", heap.dynamic, heap.count);
            } else {
                println!("\nheap-none");
            }
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "host_heap_new_honors_env_dynamic_slots_on_host_device",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("VICTORY_DYNAMIC_SLOTS", "393216")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        if stdout.contains("heap-none") {
            return;
        }
        let stats = stdout
            .split_once("heap-dynamic=")
            .map(|(_, rest)| rest.lines().next().unwrap_or(rest))
            .unwrap_or_else(|| panic!("child output missing heap stats: {stdout}"));
        assert!(
            stats.starts_with("393216 "),
            "HostHeap::new ignored VICTORY_DYNAMIC_SLOTS=393216: heap-dynamic={stats}"
        );
    }

    /// D3D12 hardware + WARP OOB raw-view clamp test exercising `raw_view_range`
    /// and `HostHeap::{raw_at, raw_uav_at}` with zero D3D12 debug layer errors.
    #[test]
    fn raw_view_clamp_bounds_srv_and_uav_on_hardware_and_warp() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::core::{Interface, s};

        const SHADER: &str = r#"
#define RS "DescriptorTable(SRV(t0), UAV(u0), UAV(u1))"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer out_buf : register(u1);
[RootSignature(RS)]
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    out_buf.Store(i * 4, src.Load(i * 4));
    dst.Store(i * 4, 0x11111111u * (i + 1));
}
"#;
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let _ = host();
        }
        let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))
            .expect("raw clamp test shader compiles");

        let mut ran = 0;
        for (label, software) in [("hardware", false), ("warp", true)] {
            let Some(mut harness) = WarpHarness::on(software) else {
                eprintln!("no {label} D3D12 device; skipped");
                continue;
            };
            // SAFETY: plain D3D12 test resource, descriptor, and dispatch setup.
            unsafe {
                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    queue.ClearStoredMessages();
                }
                let root: ID3D12RootSignature =
                    harness.device.CreateRootSignature(0, &code).unwrap();
                let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState =
                    harness.device.CreateComputePipelineState(&pso_desc).unwrap();

                let make_buf = |heap_type, width, flags, state| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: heap_type,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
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
                                Flags: flags,
                                ..Default::default()
                            },
                            state,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };

                let src_buf = make_buf(
                    D3D12_HEAP_TYPE_DEFAULT,
                    100,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let dst_buf = make_buf(
                    D3D12_HEAP_TYPE_DEFAULT,
                    100,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let out_buf = make_buf(
                    D3D12_HEAP_TYPE_DEFAULT,
                    64,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let upload_src = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    256,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let upload_dst = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    256,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let readback = make_buf(
                    D3D12_HEAP_TYPE_READBACK,
                    256,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                let mut up_src_ptr = std::ptr::null_mut();
                upload_src.Map(0, None, Some(&mut up_src_ptr)).unwrap();
                let mut up_dst_ptr = std::ptr::null_mut();
                upload_dst.Map(0, None, Some(&mut up_dst_ptr)).unwrap();
                for i in 0..25u32 {
                    up_src_ptr.cast::<u32>().add(i as usize).write(0xAAAA_0000 + i);
                    up_dst_ptr.cast::<u32>().add(i as usize).write(0x5555_0000 + i);
                }

                let heap: ID3D12DescriptorHeap = harness
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 3,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap();
                let step = harness
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
                let cpu_at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu0.ptr + i * step,
                };

                harness.list.CopyBufferRegion(&src_buf, 0, &upload_src, 0, 100);
                harness.list.ResourceBarrier(&[transition(
                    &src_buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
                harness.submit_and_wait();

                let out_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 16,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                harness.device.CreateUnorderedAccessView(
                    &out_buf,
                    None::<&ID3D12Resource>,
                    Some(&out_uav),
                    cpu_at(2),
                );

                let cases: &[(&str, u64, u64, [u32; 4], &[(usize, u32)])] = &[
                    (
                        "shortened_tail",
                        96,
                        16,
                        [0xAAAA_0018, 0, 0, 0],
                        &[(24, 0x1111_1111)],
                    ),
                    ("past_end", 112, 16, [0, 0, 0, 0], &[]),
                    ("unaligned", 4, 16, [0, 0, 0, 0], &[]),
                    (
                        "in_bounds",
                        16,
                        16,
                        [0xAAAA_0004, 0xAAAA_0005, 0xAAAA_0006, 0xAAAA_0007],
                        &[
                            (4, 0x1111_1111),
                            (5, 0x2222_2222),
                            (6, 0x3333_3333),
                            (7, 0x4444_4444),
                        ],
                    ),
                ];

                let local_srv_counts = [const { AtomicU64::new(0) }; 4];
                let local_uav_counts = [const { AtomicU64::new(0) }; 4];

                for &(case_name, offset, len, want_read, want_writes) in cases {
                    match raw_view_range(&src_buf, offset, len, &local_srv_counts) {
                        Some(r) => {
                            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_SRV {
                                        FirstElement: r.first,
                                        NumElements: r.elements,
                                        StructureByteStride: 0,
                                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                    },
                                },
                            };
                            harness
                                .device
                                .CreateShaderResourceView(&src_buf, Some(&desc), cpu_at(0));
                        }
                        None => {
                            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_SRV {
                                        NumElements: 1,
                                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                        ..Default::default()
                                    },
                                },
                            };
                            harness.device.CreateShaderResourceView(
                                None::<&ID3D12Resource>,
                                Some(&desc),
                                cpu_at(0),
                            );
                        }
                    }
                    match raw_view_range(&dst_buf, offset, len, &local_uav_counts) {
                        Some(r) => {
                            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV {
                                        FirstElement: r.first,
                                        NumElements: r.elements,
                                        StructureByteStride: 0,
                                        CounterOffsetInBytes: 0,
                                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                    },
                                },
                            };
                            harness.device.CreateUnorderedAccessView(
                                &dst_buf,
                                None::<&ID3D12Resource>,
                                Some(&desc),
                                cpu_at(1),
                            );
                        }
                        None => {
                            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV {
                                        NumElements: 1,
                                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                        ..Default::default()
                                    },
                                },
                            };
                            harness.device.CreateUnorderedAccessView(
                                None::<&ID3D12Resource>,
                                None::<&ID3D12Resource>,
                                Some(&desc),
                                cpu_at(1),
                            );
                        }
                    }

                    harness.list.CopyBufferRegion(&dst_buf, 0, &upload_dst, 0, 100);
                    harness.list.ResourceBarrier(&[transition(
                        &dst_buf,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);

                    harness.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    harness.list.SetComputeRootSignature(&root);
                    harness.list.SetPipelineState(&pso);
                    harness.list.SetComputeRootDescriptorTable(
                        0,
                        heap.GetGPUDescriptorHandleForHeapStart(),
                    );
                    harness.list.Dispatch(1, 1, 1);

                    harness.list.ResourceBarrier(&[
                        transition(
                            &out_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                        transition(
                            &dst_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    harness.list.CopyBufferRegion(&readback, 0, &out_buf, 0, 16);
                    harness.list.CopyBufferRegion(&readback, 16, &dst_buf, 0, 100);
                    harness.list.ResourceBarrier(&[
                        transition(
                            &out_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ),
                        transition(
                            &dst_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ),
                    ]);
                    harness.submit_and_wait();

                    let mut rb_ptr = std::ptr::null_mut();
                    readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
                    let got_read = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 4);
                    assert_eq!(got_read, want_read, "{label} {case_name}: SRV read mismatch");
                    let got_dst = std::slice::from_raw_parts(rb_ptr.cast::<u32>().add(4), 25);
                    for (idx, &val) in got_dst.iter().enumerate() {
                        let expected = want_writes
                            .iter()
                            .find(|&&(w_idx, _)| w_idx == idx)
                            .map_or(0x5555_0000 + idx as u32, |&(_, w_val)| w_val);
                        assert_eq!(val, expected, "{label} {case_name}: dst dword {idx} mismatch");
                    }
                    readback.Unmap(0, None);
                }

                assert_eq!(
                    local_srv_counts.each_ref().map(|c| c.load(Ordering::Relaxed)),
                    [1, 1, 0, 1],
                    "{label}: SRV clamp counts"
                );
                assert_eq!(
                    local_uav_counts.each_ref().map(|c| c.load(Ordering::Relaxed)),
                    [1, 1, 0, 1],
                    "{label}: UAV clamp counts"
                );

                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    let mut severities = [
                        D3D12_MESSAGE_SEVERITY_CORRUPTION,
                        D3D12_MESSAGE_SEVERITY_ERROR,
                    ];
                    let filter = D3D12_INFO_QUEUE_FILTER {
                        AllowList: D3D12_INFO_QUEUE_FILTER_DESC {
                            NumSeverities: severities.len() as u32,
                            pSeverityList: severities.as_mut_ptr(),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    queue.PushRetrievalFilter(&filter).unwrap();
                    assert_eq!(
                        queue.GetNumStoredMessagesAllowedByRetrievalFilter(),
                        0,
                        "{label}: D3D12 debug layer errors"
                    );
                    queue.PopRetrievalFilter();
                } else {
                    assert!(
                        !debug,
                        "{label}: expected D3D12 info queue under VICTORY_D3D12_DEBUG=1"
                    );
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no D3D12 device available for raw view clamp test");

        if let (Some(h), Some(host_dev)) = (HostHeap::new(false, 4), host())
            && let Some(buf) = host_dev.uav_buffer(100)
        {
            let before = raw_view_counts();
            let slot = h.dynamic(2).expect("two dynamic slots");
            for (off, len) in [(112, 16), (96, 16), (0, 1), (4, 16)] {
                h.raw_at(slot, &buf, off, len);
                h.raw_uav_at(slot + 1, &buf, off, len, victory_shader::emit::MARK_SINK_ENTRY);
            }
            let after = raw_view_counts();
            for kind in 0..2 {
                for cut in 0..4 {
                    assert!(
                        after[kind][cut] > before[kind][cut],
                        "raw_view_counts()[{kind}][{cut}] did not increment: before={before:?} after={after:?}"
                    );
                }
            }
            h.release(h.id(), slot, 2, true);
        }
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

/// Matching single-descriptor ranges for one newly allocated table.
#[derive(Default)]
pub(crate) struct TableBatch {
    sources: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    destinations: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
}

impl TableBatch {
    pub(crate) fn flush(&mut self, counts: &mut crate::cpu_counts::Table) {
        let n = self.sources.len() as u32;
        if n == 0 {
            return;
        }
        let device = &host().expect("staged descriptors have a host device").device;
        let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
        // SAFETY: sources are this recording's live private descriptors.
        // Destinations are reserved until table retirement. Each range has one slot.
        unsafe {
            if n == 1 {
                device.CopyDescriptorsSimple(1, self.destinations[0], self.sources[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            } else {
                device.CopyDescriptors(
                    n, self.destinations.as_ptr(), None,
                    n, self.sources.as_ptr(), None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
        if let Some(start) = start {
            counts.ns += start.elapsed().as_nanos() as u64;
            counts.calls += 1;
            counts.batched += u64::from(n);
        }
        self.sources.clear();
        self.destinations.clear();
    }
}

/// Result of [`HostHeap::make_listed_v2`] (`VICTORY_LIST_FAST_V2=1`).
pub(crate) struct ListedV2 {
    pub(crate) listed: Listed,
    /// Cached `(Shadow, address, len)` for non-texture `View::Placed` buffer
    /// views (`resource[0] == 1`) when a refresh/UAV check is due.
    pub(crate) placed_buf: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// True when `listed.ready` was already updated inside `LIST_VIEWS` so the
    /// caller can skip `note_listed`.
    pub(crate) ready_updated_in_place: bool,
}

/// Zero-allocation stack batch of CPU->shader-visible descriptor copies for
/// one newly allocated dynamic table (`VICTORY_LIST_FAST_V2=1`). Coalesces
/// contiguous runs into a single `CopyDescriptorsSimple(n, ...)` call and
/// otherwise emits one `CopyDescriptors(n, ...)` call.
pub(crate) struct CopyBatch {
    dsts: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    srcs: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    len: usize,
    step: usize,
}

impl CopyBatch {
    #[inline]
    pub(crate) fn new(step: usize) -> Self {
        Self {
            dsts: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            srcs: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            len: 0,
            step,
        }
    }

    #[inline]
    pub(crate) fn push(
        &mut self,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        counts: &mut crate::cpu_counts::Table,
    ) {
        if self.len == 64 {
            self.flush(counts);
        }
        self.dsts[self.len] = dst;
        self.srcs[self.len] = src;
        self.len += 1;
    }

    pub(crate) fn flush(&mut self, counts: &mut crate::cpu_counts::Table) {
        let n = self.len;
        if n == 0 {
            return;
        }
        let device = &host().expect("staged descriptors have a host device").device;
        let start = crate::cpu_counts::enabled().then(std::time::Instant::now);
        let step = self.step;
        let contiguous = |handles: &[D3D12_CPU_DESCRIPTOR_HANDLE]| -> bool {
            let base = handles[0].ptr;
            handles.iter().enumerate().all(|(i, h)| h.ptr == base + i * step)
        };
        // SAFETY: sources are this recording's live private descriptors.
        // Destinations are reserved until table retirement.
        unsafe {
            if n == 1 {
                device.CopyDescriptorsSimple(1, self.dsts[0], self.srcs[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            } else if step > 0 && contiguous(&self.dsts[..n]) && contiguous(&self.srcs[..n]) {
                device.CopyDescriptorsSimple(n as u32, self.dsts[0], self.srcs[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            } else {
                device.CopyDescriptors(
                    n as u32,
                    self.dsts.as_ptr(),
                    None,
                    n as u32,
                    self.srcs.as_ptr(),
                    None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
        if let Some(start) = start {
            counts.ns += start.elapsed().as_nanos() as u64;
            counts.calls += 1;
            counts.batched += n as u64;
        }
        self.len = 0;
    }
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    twin_written: bool,
    stride_word: u32,
    kept: Kept,
    /// Write marks: the mark entry of the view (`crate::write_marks::mark_entry`)
    /// and of its raw twin (moved, raw: its own entry), from the final
    /// descriptors.
    entry: [u32; 2],
    twin_entry: [u32; 2],
    listed: Listed,
    /// Cached `(Weak<Shadow>, address, len)` for placed buffer views
    /// (`VICTORY_LIST_FAST_V2=1`), validated by `crate::shadow::shadow_changes()`.
    buf_copy: Option<(std::sync::Weak<crate::shadow::Shadow>, u64, u64)>,
    buf_copy_gen: u64,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
struct ListViews {
    recording: u64,
    cast_gen: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    const SLOTS: u32 = 8192;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews { recording: 0, cast_gen: 0, heap, step, start, made: Default::default() })
        }
    }

    /// Only the current pair may be changed while a list entry is built.
    fn with_slots<T>(&self, i: u32, make: impl FnOnce() -> T) -> T {
        struct Restore([usize; 2]);
        impl Drop for Restore {
            fn drop(&mut self) {
                LISTED_SLOTS.set(self.0);
            }
        }
        let _restore = Restore(LISTED_SLOTS.replace([self.slot(i).ptr, self.slot(i + 1).ptr]));
        make()
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
    static LISTED_SLOTS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<HeldView> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        let view = &views.made.get(&words)?.view;
        if view.resources() == [0, 0] || !super::hold_views() {
            Some((view.clone(), ViewRefs::default()))
        } else {
            view_held_at(words[1], words[2])
        }
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

#[cfg(test)]
mod zero_alloc_tests {
    use super::*;

    /// A dynamic slot (past the title's `count`, with no `Made` key) that
    /// shows a host texture is still reported by `slots_showing_checked`, not
    /// a title slot a draw makes again: slot eviction then counts the texture
    /// as blocked and leaves it.
    #[test]
    fn a_dynamic_slot_showing_a_texture_still_blocks_its_eviction() {
        use windows::core::Interface;

        let Some(h) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let s0 = heap.dynamic(1).unwrap();
        assert!(s0 >= heap.count, "a dynamic slot lies past the title's");
        assert_eq!(heap.made.get(s0), None, "and has no Made key");
        let (buf, _) = h.upload_buffer(256).expect("upload buffer");
        let raw = buf.as_raw() as usize;
        heap.keep_ref(s0, Some(&buf));
        let found = heap.slots_showing_checked(&std::collections::HashSet::from([raw]), 0, 0);
        assert_eq!(found.len(), 1, "the dynamic slot is reported");
        let (index, shown, key, ok, _, indexed) = found[0];
        assert_eq!((index, shown, key), (s0, raw, 0));
        assert!(!ok && !indexed, "neither made again by a draw nor picked by index: blocked");
        heap.keep_ref(s0, None);
    }

    // The runtime reads the switch once. Exercise the same descriptor
    // readback and slot-reuse fixtures in two fresh processes.
    #[test]
    fn retire_batch_gpu_readback_in_both_modes() {
        for batch in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--test-threads=1",
                "batched_listed_tables_match_immediate_copies_on_the_card",
                "retire_batch_dynamic_slot_reuse_keeps_the_current_resource",
            ]);
            if batch {
                command.env("VICTORY_RETIRE_BATCH", "1");
            } else {
                command.env_remove("VICTORY_RETIRE_BATCH");
            }
            let output = command.output().expect("run descriptor fixtures");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("2 passed"),
                "retire_batch={batch}: {stdout} {}", String::from_utf8_lossy(&output.stderr));
        }
    }

    #[test]
    fn retire_batch_dynamic_slot_reuse_keeps_the_current_resource() {
        use windows::core::Interface;

        let h = host().expect("host device for dynamic slot test");
        let heap = HostHeap::new_with(false, 4, Some(128), Some(16)).unwrap();
        let resources: Vec<_> = (0..3).map(|_| h.upload_buffer(256).unwrap().0).collect();
        let mut seed = 7u64;
        for _ in 0..256 {
            let slot = heap.dynamic(1).unwrap();
            for _ in 0..24 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let value = resources.get(((seed >> 32) % 4) as usize);
                if seed & 1 == 0 {
                    heap.keep(slot, value.cloned());
                } else {
                    heap.keep_ref(slot, value);
                }
                assert_eq!(heap.kept_in(slot).as_ref().map(Interface::as_raw), value.map(Interface::as_raw));
            }
            heap.release(heap.id(), slot, 1, true);
            assert!(heap.kept_in(slot).is_none());
        }
    }

    #[test]
    fn keep_ref_skips_clone_on_identity_and_retires_on_replacement() {
        use windows::core::Interface;

        let Some(h) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let s0 = heap.dynamic(1).unwrap();
        let (buf_a, _) = h.upload_buffer(256).expect("upload buffer A");
        let (buf_b, _) = h.upload_buffer(256).expect("upload buffer B");

        assert_eq!(crate::host::references(&buf_a), 1);
        assert_eq!(crate::host::references(&buf_b), 1);

        // First bind takes one COM reference into `kept[s0]`.
        heap.keep_ref(s0, Some(&buf_a));
        assert_eq!(crate::host::references(&buf_a), 2);
        assert_eq!(
            heap.kept_in(s0).as_ref().map(Interface::as_raw),
            Some(buf_a.as_raw())
        );
        #[cfg(feature = "diagnostics")]
        assert_eq!(heap.shows(s0, &buf_a), Some(true));

        // Repeated binds of the same COM resource short-circuit without cloning
        // or pushing duplicates into the retirement queue.
        for _ in 0..16 {
            heap.keep_ref(s0, Some(&buf_a));
        }
        assert_eq!(crate::host::references(&buf_a), 2);
        assert_eq!(
            heap.kept_in(s0).as_ref().map(Interface::as_raw),
            Some(buf_a.as_raw())
        );

        // Replacing with `buf_b` swaps the slot and retires `buf_a`.
        heap.keep_ref(s0, Some(&buf_b));
        assert_eq!(
            heap.kept_in(s0).as_ref().map(Interface::as_raw),
            Some(buf_b.as_raw())
        );
        assert_eq!(crate::host::references(&buf_b), 2);
        // `buf_a` is no longer held by the slot: refcount is 1 (dropped
        // immediately if bury_lag == 0) or 2 (local + retirement queue).
        assert!(matches!(crate::host::references(&buf_a), 1 | 2));
        #[cfg(feature = "diagnostics")]
        {
            assert_eq!(heap.shows(s0, &buf_b), Some(true));
            assert_eq!(heap.shows(s0, &buf_a), Some(false));
        }

        // Clearing to `None` retires `buf_b`; clearing again is a no-op.
        heap.keep_ref(s0, None);
        assert!(heap.kept_in(s0).is_none());
        heap.keep_ref(s0, None);
        assert!(heap.kept_in(s0).is_none());
        assert!(matches!(crate::host::references(&buf_b), 1 | 2));

        heap.release(heap.id(), s0, 1, true);
    }

    /// Verifies both modes in fresh processes: unset keeps today's exact
    /// per-slot `Mutex` layout, while `VICTORY_KEEP_REF_LOCAL=1` passes every
    /// dynamic-slot, eviction-blocking, and COM refcount fixture.
    #[test]
    fn keep_ref_local_gpu_modes_match_and_unset_uses_default_path() {
        for local in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--test-threads=1",
                "a_dynamic_slot_showing_a_texture_still_blocks_its_eviction",
                "retire_batch_dynamic_slot_reuse_keeps_the_current_resource",
                "keep_ref_skips_clone_on_identity_and_retires_on_replacement",
                "keep_ref_local_scope_deduplicates_com_refs_and_blocks_eviction",
            ]);
            command.env("VICTORY_RETIRE_BATCH", "1");
            if local {
                command.env("VICTORY_KEEP_REF_LOCAL", "1");
            } else {
                command.env_remove("VICTORY_KEEP_REF_LOCAL");
            }
            let output = command.output().expect("run keep_ref_local fixtures");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("4 passed"),
                "keep_ref_local={local}: {stdout} {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn keep_ref_local_scope_deduplicates_com_refs_and_blocks_eviction() {
        use windows::core::Interface;

        let Some(h) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new_with(false, 4, Some(128), Some(64)) else {
            return;
        };
        let local_on = keep_ref_local_on();
        assert_eq!(heap.dynamic_refs.is_some(), local_on);
        if !local_on {
            assert_eq!(heap.kept.len(), (heap.count + heap.dynamic) as usize);
            assert!(heap.dynamic_kept.is_empty());
        } else {
            assert_eq!(heap.kept.len(), heap.count as usize);
            assert_eq!(heap.dynamic_kept.len(), heap.dynamic as usize);
        }

        let first = heap.dynamic(32).unwrap();
        let (buf_a, _) = h.upload_buffer(256).expect("upload buffer A");
        let (buf_b, _) = h.upload_buffer(256).expect("upload buffer B");
        let raw_a = buf_a.as_raw() as usize;
        let raw_b = buf_b.as_raw() as usize;
        assert_eq!(crate::host::references(&buf_a), 1);

        {
            let _scope = KeepRefScope::enter();
            for k in 0..32 {
                heap.keep_ref(first + k, Some(&buf_a));
            }
            // Visible to eviction scans and `kept_in` even BEFORE scope flush.
            let found = heap.slots_showing_checked(&std::collections::HashSet::from([raw_a]), 0, 0);
            assert_eq!(found.len(), 32);
            assert_eq!(heap.kept_in(first + 15).as_ref().map(Interface::as_raw), Some(buf_a.as_raw()));
            if local_on {
                // Only 1 local COM ref for all 32 slots inside the scope!
                assert_eq!(crate::host::references(&buf_a), 2);
            }
        }
        if local_on {
            // After flush: still only 1 COM ref in DynamicRefTable for all 32 slots!
            assert_eq!(crate::host::references(&buf_a), 2);
            assert_eq!(heap.dynamic_refs.as_ref().unwrap().count_of(raw_a), 32);
        }

        // Overwrite 31 of 32 slots with buf_b inside a second scope: buf_a stays live!
        {
            let _scope = KeepRefScope::enter();
            for k in 0..31 {
                heap.keep_ref(first + k, Some(&buf_b));
            }
        }
        assert_eq!(heap.slots_showing_checked(&std::collections::HashSet::from([raw_a]), 0, 0).len(), 1);
        assert_eq!(heap.slots_showing_checked(&std::collections::HashSet::from([raw_b]), 0, 0).len(), 31);
        if local_on {
            assert_eq!(crate::host::references(&buf_a), 2);
            assert_eq!(crate::host::references(&buf_b), 2);
        }

        // Release all 32 slots with `retire_resources = true`: both resources cleared.
        heap.release(heap.id(), first, 32, true);
        assert!(heap.slots_showing_checked(&std::collections::HashSet::from([raw_a, raw_b]), 0, 0).is_empty());
        for k in 0..32 {
            assert!(heap.kept_in(first + k).is_none());
        }
        if local_on {
            assert_eq!(heap.dynamic_refs.as_ref().unwrap().entry_count(), 0);
        }
    }
}

#[cfg(test)]
mod bake_flip_tests {
    use super::*;

    #[test]
    fn stale_show_later_keeps_the_replacement_and_the_upload_key() {
        use crate::descriptor::{HEAP_IIDS, HeapDesc, Placement, SHADER_VISIBLE, VIEWS_KIND, create_heap, release};
        use crate::object::{S_OK, This};

        #[repr(C)]
        struct Extended(HeapDesc, Placement);

        struct TitleHeap(This);
        impl Drop for TitleHeap {
            fn drop(&mut self) {
                release(self.0);
            }
        }

        // This small null limit leaves one title slot and 14 dynamic slots.
        let (Some(device), Some(host_heap)) = (host(), HostHeap::new_with(false, 1, Some(15), None)) else {
            eprintln!("no host adapter or descriptor heap; skipped");
            return;
        };
        let extended = Extended(
            HeapDesc { kind: VIEWS_KIND, count: 1, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: 0, size: 0 },
        );
        let mut raw = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut raw), S_OK);
        let title = TitleHeap(raw);
        let guest = crate::descriptor::heap(title.0);
        let index = 0;
        let handle = guest.handle(index).expect("registered descriptor slot");

        // Two synthetic 2D views of equal shape, with different title backing.
        let view = |address: u32| {
            let mut desc = [0; 16];
            (desc[0], desc[1], desc[2], desc[5], desc[10]) = (98, 4, 5768, 1, address);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        crate::descriptor::record(handle, view(0x10000));
        assert_eq!(crate::descriptor::view(handle), Some(view(0x10000)));
        let (_, uploaded) = host_heap.prepare_bake_slot(index, handle).expect("first placed view");
        crate::descriptor::record(handle, view(0x20000));
        assert_eq!(crate::descriptor::view(handle), Some(view(0x20000)));
        let (_, replacement) = host_heap.prepare_bake_slot(index, handle).expect("replacement placed view");
        assert_ne!(uploaded, replacement);

        // The title recorded both descriptors while its deferred host slot was empty.
        assert!(guest.host.set(Some(host_heap)).is_ok());
        let heap = guest.host().expect("test host heap");
        let list = device.new_list().expect("host list for a deferred flip");
        let owner = std::ptr::from_ref(heap) as usize;
        let list_address = std::ptr::from_ref(&list) as usize;
        let pending_flip = || {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.iter().find(|p| p.origin.0 == list_address && p.flip.heap == owner && p.flip.index == index)
                .map(|p| (p.id, p.flip.key))
        };

        // A newer guest record with an empty host slot must not inherit the old upload.
        assert_eq!(heap.made.get(index), Some(0));
        heap.texture_slot_show_after(&list, index, handle, Some(uploaded));
        assert_eq!(pending_flip(), None);
        {
            let _made = heap.made.lock(index);
            heap.made.set(index, replacement);
            heap.quick_is(index, replacement);
        }
        heap.texture_slot_show_after(&list, index, handle, Some(uploaded));
        assert_eq!(heap.made.get(index), Some(replacement));
        assert_eq!(heap.quick[index as usize].load(Ordering::Acquire), replacement);
        assert_eq!(pending_flip(), None);

        // Schedule an ahead upload, then replace its descriptor before its callback lands.
        let set_record = |key: u64| {
            // SAFETY: the fixture owns this registered descriptor slot.
            unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, key as u32, (key >> 32) as u32]) };
        };
        set_record(uploaded);
        let ahead = heap.ahead_flip(index, handle, Some(uploaded)).expect("ahead flip");
        assert_eq!(ahead.key, uploaded);
        set_record(replacement);
        {
            let _made = heap.made.lock(index);
            heap.made.set(index, replacement);
            heap.quick_is(index, replacement);
        }
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(ahead);
        assert_eq!(heap.texture_slots_flip(), 0);
        assert_eq!(heap.made.get(index), Some(replacement));

        // An upload that only schedules a flip still belongs to the first key.
        heap.texture_slot_flip(&list, index, handle, Some(uploaded));
        let (id, key) = pending_flip().expect("pending upload flip");
        assert_eq!(key, uploaded);
        let landed = take_pending_list_flip(id).expect("upload flip");
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(landed);
        assert_eq!(heap.texture_slots_flip(), 0);
        assert_eq!(heap.made.get(index), Some(replacement));

        // Ahead flip for a sharper mip keeps the old view shown (no neutral clear).
        let keep = heap.ahead_flip_keep(index, handle, Some(uploaded));
        assert_eq!(keep.after, 0);
        assert_eq!(keep.late, None);
        assert_eq!(keep.key, uploaded);
        assert_eq!(heap.made.get(index), Some(replacement));
        FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(keep);
        assert_eq!(heap.texture_slots_flip(), 0);
        assert_eq!(heap.made.get(index), Some(replacement));
    }

    #[test]
    fn pending_list_flips_promote_once_and_clean_up() {
        let heap = 0xdead_beefusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id1,
                origin: (1, 1),
                flip: Flip { after: 0, heap, index: 7, handle: 0, key: 11, late: Some(1) },
            });
            pending.push(PendingListFlip {
                id: id2,
                origin: (2, 1),
                flip: Flip { after: 0, heap, index: 8, handle: 0, key: 12, late: Some(1) },
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        let taken = take_pending_list_flip(id1).expect("id1 should be present");
        assert_eq!(taken.index, 7);
        assert!(take_pending_list_flip(id1).is_none(), "second take must be a no-op");
        remove_pending_list_flip(id2);
        assert!(take_pending_list_flip(id2).is_none(), "removed entry must be gone");
    }

    #[test]
    fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
        let heap = 0xcafe_babeusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for (id, idx) in [(id1, 10), (id2, 11)] {
                pending.push(PendingListFlip {
                    id,
                    origin: (3, 1),
                    flip: Flip { after: 0, heap, index: idx, handle: 0, key: 20, late: Some(1) },
                });
            }
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        struct TestGuard(u64);
        impl TestGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for TestGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
            let guard = TestGuard(id);
            Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
        };
        let cb1 = make_cb(id1);
        let cb2 = make_cb(id2);
        // Must still be present after make_cb returns (guard moved, not dropped).
        assert_eq!(cb1(), Some(10));
        assert_eq!(cb1(), None);
        drop(cb2);
        assert!(take_pending_list_flip(id2).is_none(), "dropping uncalled closure cleans up entry");
    }

    /// `VICTORY_KEEP_SHOWN=checked`: a texture of the same description elsewhere stands for the
    /// new one only where both memories begin and end alike (a move), not where a streamer
    /// gave the slot another texture of that size and format, nor where a memory is unreadable.
    #[test]
    fn a_moved_texture_is_kept_only_with_the_same_ends() {
        let memory: Vec<u8> = (0..64 * 1024u32).map(|i| (i * 31 + i / 4096) as u8).collect();
        let mut moved = memory.clone();
        let mut other = memory.clone();
        // (The middle of a move may still differ: only the ends are compared.)
        moved[20_000] ^= 0xff;
        other[64 * 1024 - 1] ^= 1;
        let all = [memory.as_slice(), moved.as_slice(), other.as_slice()];
        let base = |i: usize| (i as u64 + 1) << 32;
        let read = |at: u64, out: &mut [u8]| {
            let Some(bytes) = all.get(((at >> 32) as usize).wrapping_sub(1)) else {
                return false;
            };
            let offset = (at & 0xffff_ffff) as usize;
            match bytes.get(offset..offset + out.len()) {
                Some(src) => {
                    out.copy_from_slice(src);
                    true
                }
                None => false,
            }
        };
        let len = memory.len() as u64;
        assert!(super::same_ends(base(0), base(1), len, read));
        assert!(!super::same_ends(base(0), base(2), len, read));
        // Unreadable (no such memory) or no address: not kept.
        assert!(!super::same_ends(base(0), base(7), len, read));
        assert!(!super::same_ends(0, base(1), len, read));
        // Under 8 KiB: compared whole.
        assert!(super::same_ends(base(0), base(1), 6000, read));
    }

    #[test]
    fn tex_skip_unset_is_identical_to_baseline() {
        // Default switch state is off unless explicitly enabled via env var.
        if std::env::var_os("VICTORY_TEX_SKIP").is_none() {
            assert!(!super::tex_skip());
        }
        let mut q = TextureQueue::default();
        // Mix of fresh, tabled-grace, partial, recheck, away, held, and changed_soon slots.
        for i in 0..200u32 {
            let due = if i % 5 == 0 { 10 + (i as u64 % 16) } else { 0 };
            q.written(i, 10, due, false);
        }
        for i in 0..40u32 {
            let w = q.entry(i).unwrap().write;
            q.later(i, w, 10, 64);
        }
        for i in 40..70u32 {
            let w = q.entry(i).unwrap().write;
            q.partly(i, w, 11, 4096);
        }
        for i in 70..120u32 {
            let w = q.entry(i).unwrap().write;
            q.recheck(i, w, 14 + (i as u64 % 8), (0x10000 + u64::from(i) * 4096, 4096), 0xdead + u64::from(i), 0, 10);
        }
        for i in 120..140u32 {
            let w = q.entry(i).unwrap().write;
            q.hold(i, w, 30);
        }
        q.changed_soon(145, 11, 12);
        q.remove(150);

        for frame in [9u64, 10, 11, 12, 14, 18, 25, 40] {
            let mut due_off = Due::default();
            let c_off = q.collect_due_and_census_with(frame, &mut due_off, false);
            let mut due_on = Due::default();
            let c_on = q.collect_due_and_census_with(frame, &mut due_on, true);
            assert_eq!(c_off, c_on, "census mismatch at frame {frame}");
            assert_eq!(due_off.ordered(4096), due_on.ordered(4096), "ordered due mismatch at frame {frame}");
            assert_eq!(q.census_with(frame, false), q.census_with(frame, true), "census() mismatch at frame {frame}");
        }
    }

    #[test]
    fn tex_skip_park_away_retries_once_and_wakes_on_every_state_change() {
        let mut q = TextureQueue::default();
        // Slot 1: non-zero placed texture; must retry once before parking.
        q.written(1, 10, 0, false);
        let w1 = q.entry(1).unwrap().write;
        q.park_away_or_later(1, w1, 10, 64, false);
        assert!(!q.is_dormant(1), "first away look must retry 1 frame later before parking");
        assert_eq!(q.entry(1).unwrap().due, 11);
        assert_eq!(q.entry(1).unwrap().looks, 1);

        // Second away look at frame 11 parks slot 1 into the dormant suffix.
        q.park_away_or_later(1, w1, 11, 64, false);
        assert!(q.is_dormant(1), "second away look must park slot into dormant suffix");
        assert_eq!(q.active_len, 0);

        // Slot 2: address 0 (immediate park on first look).
        q.written(2, 11, 0, false);
        let w2 = q.entry(2).unwrap().write;
        q.park_away_or_later(2, w2, 11, 64, true);
        assert!(q.is_dormant(2), "address-0 slot must park immediately");
        assert_eq!(q.active_len, 0);

        // Pass at any future frame visits ZERO dormant slots, while census keeps exact counts.
        let mut due = Due::default();
        let c = q.collect_due_and_census_with(500, &mut due, true);
        assert_eq!(c, [2, 0, 2, 0, 0, 0], "census must report total=2, due=0, waiting=2");
        assert!(due.again.is_empty() && due.fresh.is_empty());
        assert!(q.all_due(u64::MAX).is_empty(), "all_due must never return dormant slots");

        // Stale ParkAway after a concurrent rewrite is ignored.
        q.written(3, 12, 0, false);
        let w3_old = q.entry(3).unwrap().write;
        q.written(3, 12, 0, false);
        q.park_away_or_later(3, w3_old, 12, 64, true);
        assert!(!q.is_dormant(3), "stale ParkAway must not park a rewritten slot");

        // Wake slot 1 via changed() (memory remapped/allocated).
        q.changed(1, 20, 21);
        assert!(!q.is_dormant(1), "changed() must activate dormant slot");
        let mut due = Due::default();
        let _ = q.collect_due_and_census_with(21, &mut due, true);
        let (order, _) = due.ordered(16);
        assert!(order.iter().any(|&(s, _)| s == 1), "woken slot 1 must be due at frame 21");

        // Wake slot 2 via written() (descriptor rewritten).
        q.written(2, 22, 0, false);
        assert!(!q.is_dormant(2), "written() must activate dormant slot");
        let mut due = Due::default();
        let _ = q.collect_due_and_census_with(22, &mut due, true);
        let (order, _) = due.ordered(16);
        assert!(order.iter().any(|&(s, _)| s == 2), "rewritten slot 2 must be due immediately");

        // Park slots 1 and 2 again, wake 1 via changed_soon(), wake 2 via wake_all_away().
        let w1 = q.entry(1).unwrap().write;
        let w2 = q.entry(2).unwrap().write;
        q.park_away_or_later(1, w1, 23, 64, true);
        q.park_away_or_later(2, w2, 23, 64, true);
        assert!(q.is_dormant(1) && q.is_dormant(2));

        q.changed_soon(1, 24, 25);
        assert!(!q.is_dormant(1));
        assert!(q.is_dormant(2));

        assert_eq!(q.wake_all_away(30), 1);
        assert!(!q.is_dormant(2));
        let mut due = Due::default();
        let _ = q.collect_due_and_census_with(30, &mut due, true);
        let (order, _) = due.ordered(16);
        assert!(order.iter().any(|&(s, _)| s == 2), "wake_all_away must make slot 2 due at frame 30");

        // Removing a dormant slot directly preserves partition and counts.
        let w2 = q.entry(2).unwrap().write;
        q.park_away_or_later(2, w2, 31, 64, true);
        assert!(q.is_dormant(2));
        assert!(q.take_out(2));
        assert!(q.entry(2).is_none());
        assert_eq!(q.census_with(31, true)[2], 0);
    }

    #[test]
    fn tex_skip_active_dormant_invariants_fuzz() {
        let mut q = TextureQueue::default();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let check_invariants = |q: &TextureQueue, frame: u64| {
            assert_eq!(q.by_slot.len(), q.entries.len());
            assert!(q.active_len <= q.entries.len());
            let mut ref_counts = [0u64; 3];
            let mut ref_due = Due::default();
            let mut ref_c = [q.entries.len() as u64, 0, 0, 0, 0, 0];
            for (pos, e) in q.entries.iter().enumerate() {
                assert_eq!(q.by_slot.get(&e.index).copied(), Some(pos as u32));
                if pos < q.active_len {
                    assert_eq!(e.flags & FLAG_DORMANT, 0, "active entry has FLAG_DORMANT");
                    assert!(q.min_active_due.load(std::sync::atomic::Ordering::Relaxed) <= e.due, "min_active_due violated");
                } else {
                    assert_ne!(e.flags & FLAG_DORMANT, 0, "dormant entry missing FLAG_DORMANT");
                    assert_eq!(e.due, u64::MAX, "dormant entry due != u64::MAX");
                }
                if let Some(k) = TextureQueue::entry_census_kind(e) {
                    ref_counts[k] += 1;
                }
                let mapped = e.flags & FLAG_MAPPED != 0;
                let again = e.flags & FLAG_CHECKED != 0;
                if mapped {
                    ref_c[3] += 1;
                } else if again {
                    ref_c[5] += 1;
                } else if e.looks > 0 {
                    ref_c[2] += 1;
                }
                if pos < q.active_len && e.due <= frame {
                    ref_c[1] += 1;
                    if !again {
                        ref_c[4] = ref_c[4].max(frame.saturating_sub(e.written));
                    }
                    if e.looks > 0 || mapped || e.flags & FLAG_SOON != 0 {
                        let cp = if again {
                            q.checked.get(&e.index).map_or(NO_CHECKED, |&chk| {
                                let p = ref_due.checked.len() as u32;
                                ref_due.checked.push(chk);
                                p
                            })
                        } else {
                            NO_CHECKED
                        };
                        ref_due.again.push((e.index, e.write, cp));
                    } else {
                        ref_due.fresh.push((e.index, e.write));
                    }
                }
            }
            assert_eq!(q.counts, ref_counts, "O(1) counts drifted");
            let mut got_due = Due::default();
            let got_c = q.collect_due_and_census_with(frame, &mut got_due, true);
            assert_eq!(got_c, ref_c, "collect_due_and_census mismatch at frame {frame}");
            assert_eq!(got_due.ordered(4096), ref_due.ordered(4096), "ordered slots mismatch at frame {frame}");
            assert_eq!(q.census_with(frame, true), ref_c, "census mismatch at frame {frame}");
        };

        let mut frame = 10u64;
        for step in 0..2000u32 {
            let slot = (next() % 256) as u32;
            match next() % 11 {
                0 | 1 => {
                    let due = if next() % 3 == 0 { frame + (next() % 10) } else { 0 };
                    q.written(slot, frame, due, next() % 4 == 0);
                }
                2 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.park_away_or_later(slot, w, frame, 32, next() % 3 == 0);
                    }
                }
                3 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.later(slot, w, frame, 32);
                    }
                }
                4 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.partly(slot, w, frame + 1, 4096);
                    }
                }
                5 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.recheck(slot, w, frame + 4, (0x20000, 4096), 0xabc1, 0, frame);
                    }
                }
                6 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.hold(slot, w, frame + 20);
                    }
                }
                7 => {
                    q.room(frame);
                }
                8 => {
                    if next() % 2 == 0 {
                        q.changed(slot, frame, frame + 1);
                    } else {
                        q.changed_soon(slot, frame, frame + 1);
                    }
                }
                9 => {
                    if let Some(w) = q.entry(slot).map(|e| e.write) {
                        q.done(slot, w);
                    } else {
                        q.remove(slot);
                    }
                }
                _ => {
                    if next() % 8 == 0 {
                        q.wake_all_away(frame);
                    } else {
                        frame += 1;
                    }
                }
            }
            if step % 25 == 0 {
                check_invariants(&q, frame);
            }
        }
        check_invariants(&q, frame + 100);
    }

    #[test]
    fn tex_skip_host_heap_exclusivity_and_wakeup() {
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        let make_view = |at: u64, width: u32, height: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, height, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        // Slot 1: exclusive 64x64 BC7 texture at a unique high address.
        let at1 = 0x7fec_0000_0000u64;
        assert!(heap.note_buffer(1, Some(&make_view(at1, 64, 64)), false).is_empty());
        assert!(heap.texture_slot_in_spans_exclusively(1));

        // Slot 2: large 512x512 BC7 texture; slot 3 nested inside its tail past HEAD (4 KiB).
        let at2 = 0x7fec_1000_0000u64;
        assert!(heap.note_buffer(2, Some(&make_view(at2, 512, 512)), false).is_empty());
        assert!(heap.texture_slot_in_spans_exclusively(2));
        assert!(heap.note_buffer(3, Some(&make_view(at2 + 0x8000, 64, 64)), false).is_empty());
        // Slot 2 now has slot 3 starting inside its range, so it must NOT be parked.
        assert!(!heap.texture_slot_in_spans_exclusively(2));
        assert!(heap.texture_slot_in_spans_exclusively(3));

        // Park slot 1 via texture_slot_park_away (1st look retries, 2nd parks).
        let w1 = heap.queue(super::super::queue_site::OTHER).entry(1).unwrap().write;
        heap.texture_slot_park_away(1, w1, 10, 64, false);
        assert!(!heap.queue(super::super::queue_site::OTHER).is_dormant(1));
        heap.texture_slot_park_away(1, w1, 11, 64, false);
        assert!(heap.queue(super::super::queue_site::OTHER).is_dormant(1));

        // Simulate memory arriving at `at1`: remapped() -> texture_slots_remapped() wakes slot 1.
        super::remapped(at1 as usize, 4096);
        let woke = heap.texture_slots_remapped(20);
        assert!(woke >= 1);
        let q = heap.queue(super::super::queue_site::OTHER);
        assert!(!q.is_dormant(1), "remapped() must wake parked slot 1");
        assert_eq!(q.entry(1).unwrap().due, 21);
        drop(q);

        // Same-frame table re-read removes a rewritten table slot immediately when reread is on.
        heap.tabled_in_as(4, true, 30, true);
        heap.queue_texture(4, true, false, 30);
        assert!(heap.texture_slot_queued(4));
        heap.tabled_in_as(4, true, 30, true);
        assert!(!heap.texture_slot_queued(4), "same-frame re-read must remove rewritten table slot");
    }

    #[test]
    fn tex_skip_late_rechecks_survive_dormant_parking() {
        const RECHECK_WAIT: [u64; 5] = [4, 12, 40, 120, 400];
        let mut q = TextureQueue::default();
        // Park 200 unmapped away slots into the dormant suffix.
        for s in 0..200u32 {
            q.written(s, 10, 0, false);
            let w = q.entry(s).unwrap().write;
            q.park_away_or_later(s, w, 10, 64, true);
            assert!(q.is_dormant(s));
        }
        // Upload slot 500 and schedule all 5 RECHECK_FRAMES steps (no early retirement).
        q.written(500, 10, 0, false);
        let w = q.entry(500).unwrap().write;
        let mut next_due = 10 + RECHECK_WAIT[0];
        q.recheck(500, w, next_due, (0x7fea_0000_0000, 65_536), 0xfeed_face, 0, 10);

        for expected_looks in 0u8..5 {
            // One frame before due: O(1) min_active_due fast path returns nothing.
            let mut due = Due::default();
            let c = q.collect_due_and_census_with(next_due - 1, &mut due, true);
            assert_eq!(c, [201, 0, 200, 0, 0, 1]);
            assert!(due.again.is_empty() && due.fresh.is_empty());

            // On the due frame: slot 500 is delivered with exact Checked metadata.
            let mut due = Due::default();
            let c = q.collect_due_and_census_with(next_due, &mut due, true);
            assert_eq!(c[1], 1);
            let (order, known) = due.ordered(16);
            assert_eq!(order, [(500, w)]);
            let (_, _, _, looks, _) = known[0].expect("Checked metadata missing");
            assert_eq!(looks, expected_looks);

            if let Some(&wait) = RECHECK_WAIT.get(usize::from(looks) + 1) {
                next_due += wait;
                q.recheck(500, w, next_due, (0x7fea_0000_0000, 65_536), 0xfeed_face, looks + 1, 10);
            } else {
                q.done(500, w);
            }
        }
        assert!(q.entry(500).is_none());
        assert_eq!(q.active_len, 0);
        assert_eq!(q.entries.len(), 200);
    }

    /// CPU microbenchmark: compares baseline full-queue scans + repeated `away`
    /// polling visits against `VICTORY_TEX_SKIP=1`'s active/dormant partition
    /// + `min_active_due` fast path (keeping all 5 `RECHECK_FRAMES` intact)
    /// over a realistic v2.1-rc2 workload (3,000 passes = ~10 s of early+frame passes).
    /// Run via build lane:
    /// `test -p victory-gpu --release --lib tex_skip_bench_scan_and_visits -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn tex_skip_bench_scan_and_visits() {
        const AWAY_SLOTS: u32 = 4000;
        const RECHECK_SLOTS: u32 = 1500;
        const PASSES: u64 = 3000;
        const RECHECK_WAIT: [u64; 5] = [4, 12, 40, 120, 400];

        let run_sim = |skip: bool| -> (std::time::Duration, u64, u64) {
            let mut q = TextureQueue::default();
            for s in 0..AWAY_SLOTS {
                q.written(s, 1, 0, false);
            }
            for s in AWAY_SLOTS..(AWAY_SLOTS + RECHECK_SLOTS) {
                q.written(s, 1, 0, false);
                let w = q.entry(s).unwrap().write;
                q.recheck(s, w, 5, (0x1_0000_0000 + u64::from(s) * 4096, 4096), 0x1234, 0, 1);
            }

            let t0 = std::time::Instant::now();
            let mut total_visits = 0u64;
            let mut total_entries_scanned = 0u64;
            let mut due = Due::with_capacity([512, 512, 512, 0, 0, 0], false);
            for pass in 0..PASSES {
                let frame = 2 + pass / 2;
                // Simulate 5 fresh slots arriving every 10 passes + 1 remap waking an away slot every 50 passes.
                if pass % 10 == 0 {
                    for k in 0..5u32 {
                        let slot = 10_000 + ((pass as u32 / 10) * 5 + k) % 2000;
                        q.written(slot, frame, 0, false);
                    }
                }
                if pass % 50 == 25 {
                    q.changed((pass as u32 / 50) % AWAY_SLOTS, frame, frame + 1);
                }

                due.again.clear();
                due.fresh.clear();
                due.checked.clear();
                let scanned = if skip {
                    if q.active_len == 0 || frame < q.min_active_due.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { q.active_len as u64 }
                } else {
                    q.entries.len() as u64
                };
                total_entries_scanned += scanned;
                let _c = q.collect_due_and_census_with(frame, &mut due, skip);
                let (order, known) = std::mem::take(&mut due).ordered(4096);
                total_visits += order.len() as u64;
                for ((slot, write), chk) in order.into_iter().zip(known) {
                    if slot < AWAY_SLOTS {
                        if skip {
                            q.park_away_or_later(slot, write, frame, 128, false);
                        } else {
                            q.later(slot, write, frame, 128);
                        }
                    } else if let Some((at, len, print, looks, up)) = chk {
                        if let Some(&wait) = RECHECK_WAIT.get(usize::from(looks) + 1) {
                            q.recheck(slot, write, frame + wait, (at, len), print, looks + 1, up);
                        } else {
                            q.done(slot, write);
                        }
                    } else {
                        q.recheck(slot, write, frame + 4, (0x3_0000_0000 + u64::from(slot) * 4096, 4096), 0x9999, 0, frame);
                    }
                }
            }
            (t0.elapsed(), total_visits, total_entries_scanned)
        };

        let (base_dur, base_visits, base_scanned) = run_sim(false);
        let (skip_dur, skip_visits, skip_scanned) = run_sim(true);
        println!(
            "tex_skip_bench_scan_and_visits ({PASSES} passes): \
             BASE={:.3} ms ({:.2} us/pass, visits={base_visits}, entries_scanned={base_scanned}) | \
             SKIP={:.3} ms ({:.2} us/pass, visits={skip_visits}, entries_scanned={skip_scanned}) | \
             speedup={:.2}x visits_cut={:.1}% scan_cut={:.1}%",
            base_dur.as_secs_f64() * 1e3,
            base_dur.as_secs_f64() * 1e6 / PASSES as f64,
            skip_dur.as_secs_f64() * 1e3,
            skip_dur.as_secs_f64() * 1e6 / PASSES as f64,
            base_dur.as_secs_f64() / skip_dur.as_secs_f64().max(1e-9),
            100.0 * (1.0 - skip_visits as f64 / base_visits.max(1) as f64),
            100.0 * (1.0 - skip_scanned as f64 / base_scanned.max(1) as f64),
        );
        assert!(skip_visits < base_visits / 2, "expected >50% fewer no-op slot visits");
        assert!(skip_scanned < base_scanned / 5, "expected >80% fewer queue entries scanned");
    }

    #[test]
    fn remapped_gathered_flushes_in_order_and_on_panic() {
        use std::sync::atomic::Ordering::Relaxed;
        // Ensure SPANNED covers our synthetic range so `remapped` records it.
        let base: usize = 0x4000_0000;
        let page: usize = 0x1_0000;
        SPANNED[0].fetch_min(base as u64, Relaxed);
        SPANNED[1].fetch_max((base + 16 * page) as u64, Relaxed);
        // Drain any prior test entries.
        let _ = REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).drain(..);

        // Unset / ungathered path records immediately.
        remapped(base, page);
        {
            let mut q = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            assert!(q.contains(&(base as u64, (base + page) as u64)));
            q.clear();
        }

        // Gathered path buffers until outer scope ends, merges contiguous ranges,
        // and supports nested `remapped_gathered` scopes without premature flush.
        remapped_gathered(|| {
            remapped(base + 2 * page, page);
            remapped_gathered(|| {
                remapped(base + 3 * page, page);
            });
            remapped(base + 5 * page, page);
            // Still buffered in TLS, not yet flushed to REMAPPED.
            let q = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!q.contains(&((base + 2 * page) as u64, (base + 4 * page) as u64)));
        });
        {
            let mut q = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            assert!(q.contains(&((base + 2 * page) as u64, (base + 4 * page) as u64)));
            assert!(q.contains(&((base + 5 * page) as u64, (base + 6 * page) as u64)));
            q.clear();
        }

        // Panic inside `remapped_gathered` still flushes via Drop guard and clears TLS.
        let panicked = std::panic::catch_unwind(|| {
            remapped_gathered(|| {
                remapped(base + 7 * page, page);
                panic!("simulated failure");
            });
        });
        assert!(panicked.is_err());
        {
            let mut q = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
            assert!(q.contains(&((base + 7 * page) as u64, (base + 8 * page) as u64)));
            q.clear();
        }
        assert!(GATHERED.with_borrow(Option::is_none));
    }
}

#[cfg(all(test, windows))]
mod audit_regressions {
    use super::*;
    #[test]
    fn audit_shared_copy_table() {
        audit_shared_copy(false);
    }

    #[test]
    fn audit_shared_copy_stale() {
        audit_shared_copy(true);
    }

    fn audit_shared_copy(stale: bool) {
        use crate::descriptor::{
            FUNCTIONS, Heap, HeapDesc, SHADER_HEAPS, SHADER_VISIBLE, VIEW_TAG, mirror_range,
            words_for,
        };
        use crate::object::Object;
        let bytes = vec![0u8; 65536];
        let address = bytes.as_ptr() as u64;
        let view = |width| {
            let mut desc = [0; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(
                false,
                [3, 0, 0, 0, width, 0, 64, 0x10001, 98, 1, 0, 0x105, 0, 0],
                desc,
            )
        };
        let words = words_for(view(64));
        let mut records = [0u32; 64];
        records[..3].copy_from_slice(&[VIEW_TAG, words[0], words[1]]);
        let start = records.as_ptr() as u64;
        let heap = Box::new(Heap {
            object: Object::new(&FUNCTIONS),
            desc: HeapDesc {
                kind: 0,
                count: 8,
                flags: SHADER_VISIBLE,
                nodes: 0,
            },
            start,
            memory: None,
            host: Default::default(),
            pending: Default::default(),
            written: None,
        });
        let Some(host_heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        heap.host.set(Some(host_heap)).ok().unwrap();
        SHADER_HEAPS
            .write()
            .unwrap()
            .push((start, start + 256, &*heap as *const Heap as usize));
        let h = heap.host.get().unwrap().as_ref().unwrap();
        std::thread::scope(|s| {
            // Pause the copy at slot 1 so the observer runs after slot 0 was mirrored.
            let second = h.made.lock(1);
            let a = s.spawn(move || mirror_range(start, 2, 32));
            let limit = std::time::Instant::now() + std::time::Duration::from_secs(8);
            let mut reached = false;
            while std::time::Instant::now() < limit {
                if !h.spanned.all(|i| i == 0).is_empty() {
                    reached = true;
                    break;
                }
                std::thread::yield_now();
            }
            if reached {
                // Wait until the producer has released the first slot.
                drop(h.made.lock(0));
                if stale {
                    let victims = h.note_buffer(2, Some(&view(128)), false);
                    assert!(victims.iter().any(|&(slot, _)| slot == 0));
                    h.unmake_stale(2, victims);
                } else {
                    h.texture_slot_tabled(0, true);
                }
            }
            drop(second);
            a.join().unwrap();
            assert!(reached);
        });
        let order = h.texture_slots_due(u64::MAX, 16).0;
        assert!(
            !order.iter().any(|&(i, _)| i == 0),
            "shared bulk mirror left slot 0 queued: {order:?}"
        );
    }

    #[test]
    fn partly_remake_after_upload_waits_for_submission_and_finds_all_slots() {
        let mut after = vec![(10, 0x2000_0000), (10, 0x2000_0000), (14, 0x3000_0000)];
        let mut now = Vec::new();

        // While the upload submission (10) is still in flight, nothing is remade.
        assert!(take_ready_reshown_from(&mut after, &mut now, 9).is_empty());
        assert_eq!(after.len(), 3);

        // Once submission 10 finishes, 0x2000_0000 is promoted once; submission 14 stays pending.
        let ready = take_ready_reshown_from(&mut after, &mut now, 10);
        assert_eq!(ready, vec![0x2000_0000]);
        assert_eq!(after, vec![(14, 0x3000_0000)]);

        // Multiple slots sharing the same placed texture address are all selected for remake.
        let mut spans = Spans::default();
        let _ = spans.note(12, 0x2000_0000, 0x2010_0000, true);
        let _ = spans.note(48, 0x2000_0000, 0x2010_0000, true);
        let _ = spans.note(99, 0x3000_0000, 0x3010_0000, true);
        let mut slots: Vec<u32> = ready.iter().flat_map(|&start| spans.slots_at(start)).collect();
        slots.sort_unstable();
        assert_eq!(slots, vec![12, 48]);

        // Once submission 14 finishes, the second texture's slot is promoted.
        let ready2 = take_ready_reshown_from(&mut after, &mut now, 14);
        assert_eq!(ready2, vec![0x3000_0000]);
        assert!(after.is_empty());
        assert_eq!(spans.slots_at(ready2[0]), vec![99]);
    }

    #[test]
    fn partly_clamp_and_copy_base_compose_for_2d_and_array_and_leave_cube_untouched() {
        // Title texture has 10 mips; host copy begins at base 2 (8 host mips).
        let base = 2u32;
        let host_mips = 8u32;
        let title_mips = host_mips + base;

        let make_2d = |most: u32, mips: u32, min_lod: f32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC7_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: most,
                    MipLevels: mips,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: min_lod,
                },
            },
        };

        // Clamped to title mip 4 -> host mip 2, 6 levels left (host mips 2..7 = title mips 4..9).
        let mut clamped = make_2d(2, 8, 2.5);
        crate::tiles::show_from(&mut clamped, 4, title_mips);
        from_base(&mut clamped, base);
        let t = unsafe { clamped.Anonymous.Texture2D };
        assert_eq!(t.MostDetailedMip, 2);
        assert_eq!(t.MipLevels, 6);
        assert_eq!(t.ResourceMinLODClamp, 0.5);

        // After upload completes (shown_whole_from = 0), remaking from the title's record restores host mip 0, 8 levels.
        let mut unclamped = make_2d(2, 8, 2.5);
        from_base(&mut unclamped, base);
        let t = unsafe { unclamped.Anonymous.Texture2D };
        assert_eq!(t.MostDetailedMip, 0);
        assert_eq!(t.MipLevels, 8);
        assert_eq!(t.ResourceMinLODClamp, 0.5);

        // 2D array view of a single-slice 2D texture with pressure_copy base 4 and clamp 2 -> host mip 0, 6 levels.
        let mut arr = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC7_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 10,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        crate::tiles::show_from(&mut arr, 2, 10);
        from_pressure_base(&mut arr, 4, 6);
        let a = unsafe { arr.Anonymous.Texture2DArray };
        assert_eq!(a.MostDetailedMip, 0);
        assert_eq!(a.MipLevels, 6);

        // Cube view is left untouched by show_from.
        let mut cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC7_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 9,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        crate::tiles::show_from(&mut cube, 3, 9);
        let c = unsafe { cube.Anonymous.TextureCube };
        assert_eq!(c.MostDetailedMip, 0);
        assert_eq!(c.MipLevels, 9);
    }
}

#[cfg(test)]
mod queue_lock_opt_tests {
    use super::*;

    fn entry(index: u32, due: u64, written: u64, looks: u8, flags: u8) -> Entry {
        Entry { due, written, write: u64::from(index) * 10 + 1, index, looks, flags }
    }

    /// Unset `VICTORY_QUEUE_SNAPSHOT` keeps today's exact default path (OFF).
    #[test]
    fn queue_snapshot_is_off_by_default_and_unset_matches_locked_path() {
        if std::env::var_os("VICTORY_QUEUE_SNAPSHOT").is_none() {
            assert!(!queue_snapshot(), "VICTORY_QUEUE_SNAPSHOT must be off when unset");
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        for slot in 0..32u32 {
            heap.queue_texture(slot, true, false, 10 + u64::from(slot % 4));
        }
        let default_res = heap.texture_slots_due_known(100, 64);
        let locked_res = heap.texture_slots_due_known_with(100, 64, false);
        assert_eq!(default_res, locked_res);
    }

    /// Snapshot scan (`scan_due` + `fill_checked`) matches the locked scan on
    /// mixed entries across multiple frames (FoxHound `e10d6b4` parity check).
    #[test]
    fn scan_due_snapshot_matches_locked_scan_across_frames() {
        let entries = vec![
            entry(1, 5, 1, 0, 0),
            entry(2, 9, 2, 1, FLAG_CHECKED),
            entry(3, 3, 3, 2, FLAG_CHECKED),
            entry(4, 4, 1, 0, FLAG_MAPPED),
            entry(5, 1, 0, 0, FLAG_SOON),
            entry(6, 2, 2, 1, FLAG_CHECKED),
            entry(7, 6, 6, 0, 0),
            entry(8, 2, 1, 3, 0),
        ];
        let records: std::collections::HashMap<(u32, u64), Checked> = [
            ((2, 21), (0x100, 64, 7, 1, 2)),
            ((3, 31), (0x200, 128, 9, 2, 1)),
        ]
        .into_iter()
        .collect();
        for frame in [0, 3, 5, 10] {
            let mut locked = Due::default();
            let c1 = scan_due(
                &entries,
                frame,
                &mut locked,
                |i| records.get(&(i, u64::from(i) * 10 + 1)).copied(),
                None,
            );
            let mut copied = Due::default();
            let mut wanted = Vec::new();
            let c2 = scan_due(&entries, frame, &mut copied, |_| None, Some(&mut wanted));
            fill_checked(&mut copied, &wanted, |i, w| records.get(&(i, w)).copied());
            assert_eq!(c1, c2, "counts mismatch at frame {frame}");
            assert_eq!(locked.again, copied.again, "again mismatch at frame {frame}");
            assert_eq!(locked.fresh, copied.fresh, "fresh mismatch at frame {frame}");
            assert_eq!(locked.checked, copied.checked, "checked mismatch at frame {frame}");
            assert_eq!(census_slice(&entries, frame), c1, "census_slice mismatch at frame {frame}");
        }
    }

    /// Snapshot `texture_slots_due_known_with(..., true)` matches locked `false`
    /// identically on a real `HostHeap` with fresh, rechecked, mapped, held, and
    /// future slots, for both `max == 0` and `max > 0`.
    #[test]
    fn host_heap_snapshot_due_matches_locked_path() {
        let Some(heap) = HostHeap::new(false, 128) else {
            return; // no host GPU
        };
        for slot in 0..64u32 {
            heap.queue_texture(slot, true, false, 10 + u64::from(slot % 5));
        }
        // Transition some slots into recheck, partly-mapped, later, and held states.
        let mut told = Vec::new();
        for slot in 0..16u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            told.push((slot, w, 12, Told::Recheck(15 + u64::from(slot % 4), (0x1000 * u64::from(slot + 1), 4096), 0xBEEF + u64::from(slot), 1, 12)));
        }
        for slot in 16..28u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            told.push((slot, w, 12, Told::Done(Some((14 + u64::from(slot % 3), 2048 * u64::from(slot))))));
        }
        for slot in 28..36u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            told.push((slot, w, 12, Told::Later(12, 8)));
        }
        for slot in 36..44u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            told.push((slot, w, 12, Told::Held(25)));
        }
        heap.texture_slots_told(&mut told);

        for frame in [10, 14, 16, 20, 30, u64::MAX] {
            for max in [0, 8, 32, 128] {
                let a = heap.texture_slots_due_known_with(frame, max, false);
                let b = heap.texture_slots_due_known_with(frame, max, true);
                assert_eq!(a, b, "mismatch at frame={frame} max={max}");
            }
        }
    }

    /// No torn read (deterministic): if a slot is overwritten and re-checked
    /// between the snapshot copy and `fill_checked`, `checked_if_same` MUST NOT
    /// pair the older snapshot `write` with the newer generation's `Checked`.
    #[test]
    fn snapshot_fill_checked_never_returns_torn_record_after_overwrite() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let mut q = TextureQueue::with_marks(marks);
        q.written(10, 1, 0, false);
        let w10_old = q.entry(10).unwrap().write;
        q.recheck(10, w10_old, 5, (0x1000, 4096), 0x1111, 1, 1);

        q.written(11, 1, 0, false);
        let w11_old = q.entry(11).unwrap().write;
        q.recheck(11, w11_old, 5, (0x2000, 4096), 0x2222, 1, 1);

        q.written(12, 1, 0, false);
        let w12 = q.entry(12).unwrap().write;
        q.recheck(12, w12, 5, (0x3000, 4096), 0x3333, 1, 1);

        // Phase 1: snapshot copy + lock-free scan.
        let mut snap = Vec::new();
        q.copy_entries(&mut snap);
        let mut due = Due::default();
        let mut wanted = Vec::new();
        let _ = scan_due(&snap, 10, &mut due, |_| None, Some(&mut wanted));

        // Concurrent mutation between Phase 1 and Phase 2:
        // - Slot 10 is overwritten and re-uploaded with a brand new Checked record.
        q.written(10, 10, 0, false);
        let w10_new = q.entry(10).unwrap().write;
        assert_ne!(w10_new, w10_old);
        q.recheck(10, w10_new, 10, (0x9999, 8192), 0x9999, 1, 10);
        // - Slot 11 is removed.
        q.done(11, w11_old);

        // Phase 2: resolve deferred Checked records with generation check.
        fill_checked(&mut due, &wanted, |index, write| q.checked_if_same(index, write));
        let (order, known) = due.ordered(16);
        for ((slot, write), rec) in order.into_iter().zip(known) {
            match slot {
                10 => {
                    assert_eq!(write, w10_old);
                    assert_eq!(rec, None, "torn read: old write paired with newer Checked record");
                }
                11 => {
                    assert_eq!(write, w11_old);
                    assert_eq!(rec, None, "removed slot must not return Checked record");
                }
                12 => {
                    assert_eq!(write, w12);
                    assert_eq!(rec, Some((0x3000, 4096, 0x3333, 1, 1)));
                }
                other => panic!("unexpected slot {other}"),
            }
        }
    }

    /// No torn read (multi-threaded stress): concurrent writers constantly
    /// overwrite slots and attach generation-tagged `Checked` fingerprints while
    /// concurrent snapshot readers scan the queue; every returned `(slot, write,
    /// Some(checked))` MUST match the exact same generation.
    #[test]
    fn concurrent_snapshot_readers_never_observe_torn_checked_records() {
        let Some(heap) = HostHeap::new(false, 256) else {
            return; // no host GPU
        };
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let heap = &heap;
                let done = &done;
                s.spawn(move || {
                    for iter in 0..400u64 {
                        let base = (t * 64) as u32;
                        for off in 0..32u32 {
                            let slot = base + ((off + iter as u32) & 63);
                            let write = {
                                let mut q = heap.queue(super::super::queue_site::WRITE);
                                q.written_returning(slot, iter, 0, false).unwrap()
                            };
                            let tag = write.wrapping_mul(0x10001).wrapping_add(u64::from(slot)) | 1;
                            let mut told = vec![(
                                slot,
                                write,
                                iter,
                                Told::Recheck(0, (u64::from(slot) * 4096, 4096), tag, 1, iter),
                            )];
                            heap.texture_slots_told(&mut told);
                        }
                    }
                    if t == 0 {
                        done.store(true, Ordering::Release);
                    }
                });
            }
            for _ in 0..3 {
                let heap = &heap;
                let done = &done;
                s.spawn(move || {
                    let mut checked_seen = 0u64;
                    while !done.load(Ordering::Acquire) {
                        let (order, known, _) = heap.texture_slots_due_known_with(u64::MAX, 256, true);
                        for ((slot, write), rec) in order.into_iter().zip(known) {
                            if let Some((at, len, print, _, _)) = rec {
                                let expected = write.wrapping_mul(0x10001).wrapping_add(u64::from(slot)) | 1;
                                assert_eq!(at, u64::from(slot) * 4096, "torn address for slot {slot}");
                                assert_eq!(len, 4096);
                                assert_eq!(print, expected, "torn Checked fingerprint for slot {slot} write {write}");
                                checked_seen += 1;
                            }
                        }
                    }
                    assert!(checked_seen > 0, "reader should have observed checked records");
                });
            }
        });
    }

    /// No lost record (deterministic + multi-threaded): concurrent batched
    /// `QueueBatch` writes/removals and unbatched writes/tabled removals never
    /// lose a slot's final record, and `slot_state` Dekker verification repairs
    /// any interleaved flush.
    #[test]
    fn concurrent_batched_writes_and_removals_never_lose_a_record() {
        let Some(heap) = HostHeap::new(false, 512) else {
            return; // no host GPU
        };
        // Deterministic Dekker interleaving 1: buffered Write superseded by a
        // later removal (keeps=false) that skipped via marks=0 -> verify undoes Write.
        {
            let mut batch = QueueBatch::default();
            heap.queue_texture_inner(5, true, false, 10, Some(&mut batch));
            // Not flushed yet: marks[5] is still 0. Now another thread removes slot 5.
            heap.queue_texture_inner(5, false, false, 10, None);
            // Flushing the older batch must NOT leave slot 5 queued.
            batch.flush(&heap);
            assert_eq!(heap.texture_slot_write(5), Some(0), "superseded batched Write leaked into queue");
        }
        // Deterministic Dekker interleaving 2: buffered RemoveIf superseded by a
        // later seen-Write (keeps=true) that skipped via marks!=0 -> verify restores Write.
        {
            heap.queue_texture(6, true, false, 10);
            let mut batch = QueueBatch::default();
            heap.queue_texture_inner(6, false, false, 10, Some(&mut batch));
            // Not flushed yet: marks[6] is still non-zero. Now another thread keeps slot 6 (seen=true).
            heap.queue_texture_inner(6, true, true, 11, None);
            // Flushing the older RemoveIf must NOT lose slot 6!
            batch.flush(&heap);
            assert_ne!(heap.texture_slot_write(6), Some(0), "superseded RemoveIf lost a live texture record");
        }

        // Multi-threaded stress: 6 threads hammer disjoint owned bands + a shared
        // overlap band with batched writes/removals; every thread ends with a
        // deterministic final state on its owned slots.
        std::thread::scope(|s| {
            for t in 0..6u32 {
                let heap = &heap;
                s.spawn(move || {
                    let mut batch = QueueBatch::default();
                    let band_start = 32 + t * 64;
                    for round in 0..25u64 {
                        for off in 0..64u32 {
                            let slot = band_start + off;
                            let tex = (round + u64::from(off)) % 3 != 0;
                            heap.queue_texture_inner(slot, tex, false, 100 + round, Some(&mut batch));
                        }
                        // Also contend on shared slots 10..26 across all threads.
                        for shared in 10..26u32 {
                            heap.queue_texture_inner(shared, (round + u64::from(t)) % 2 == 0, false, 100 + round, Some(&mut batch));
                        }
                    }
                    // Final deterministic state on each thread's owned 64 slots:
                    // even offsets = present (texture=true), odd offsets = absent (texture=false).
                    for off in 0..64u32 {
                        let slot = band_start + off;
                        heap.queue_texture_inner(slot, off % 2 == 0, false, 200, Some(&mut batch));
                    }
                    batch.flush(heap);
                });
            }
        });
        for t in 0..6u32 {
            let band_start = 32 + t * 64;
            for off in 0..64u32 {
                let slot = band_start + off;
                let present = heap.texture_slot_write(slot).unwrap() != 0;
                assert_eq!(present, off % 2 == 0, "lost or ghost record on slot {slot}");
            }
        }
    }

    /// `mirror_tabled` stamps `tabled` before queueing so a newly-mirrored
    /// texture slot never enters `TextureQueue` only to be removed lines later
    /// (hand-ported from upstream `5b485d0b4`, `qlfu`).
    #[test]
    fn mirror_tabled_batched_stamps_before_queueing_and_batches_removals() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        if !tabled_out() || !queue_marks() {
            return;
        }
        let record = |view| {
            let [i, generation] = crate::descriptor::words_for(view);
            [VIEW_TAG, i, generation]
        };
        let mut tex_resource = [0u32; 14];
        tex_resource[0] = 3; // Texture2D (non-buffer placed texture)
        let mut tex_desc = [0u32; 16];
        tex_desc[0] = 28; // R8G8B8A8_UNORM
        tex_desc[1] = 4; // Texture2D SRV
        tex_desc[10] = 0x1000;
        let tex_rec1 = record(View::Placed(false, tex_resource, tex_desc));
        tex_desc[10] = 0x2000;
        let tex_rec2 = record(View::Placed(false, tex_resource, tex_desc));
        let buf_rec = record(View::Constant(0x0000_0010_0000_0000, 256));

        let frame = crate::frame::current();
        heap.queue_texture(2, true, false, frame);
        assert!(heap.texture_slot_queued(2));

        {
            let mut batch = QueueFlusher::new(&heap);
            let (_, already1) = batch.mirror_tabled(1, tex_rec1.as_ptr() as u64).unwrap();
            assert!(already1);
            assert!(!heap.texture_slot_queued(1));
            assert_ne!(heap.tabled_stamp(1) & TABLED_READ, 0);

            let (_, already2) = batch.mirror_tabled(2, tex_rec2.as_ptr() as u64).unwrap();
            assert!(already2);
            assert_ne!(heap.tabled_stamp(2) & TABLED_READ, 0);

            let (_, already3) = batch.mirror_tabled(3, buf_rec.as_ptr() as u64).unwrap();
            assert!(already3);
            assert_eq!(heap.tabled_stamp(3) & TABLED_READ, 0);
            assert_ne!(heap.tabled_stamp(3), 0);
        }

        assert!(!heap.texture_slot_queued(1));
        assert!(!heap.texture_slot_queued(2));
        assert_eq!(heap.texture_slots_due(u64::MAX, 8).0, []);
    }

    /// Atomic empty-set counters (`len`, `mapped_count`, `checked_count`) skip
    /// `QUEUE_LOCK` cleanly when empty and still return exact values once populated.
    #[test]
    fn atomic_empty_counters_skip_lock_and_track_transitions() {
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        assert_eq!(heap.marks.len(), 0);
        assert_eq!(heap.marks.mapped_count(), 0);
        assert_eq!(heap.marks.checked_count(), 0);
        assert_eq!(heap.texture_slots_due_known_with(10, 16, true), (Vec::new(), Vec::new(), [0; 6]));
        assert_eq!(heap.texture_slot_mapped_with(1, true), 0);
        assert_eq!(heap.texture_slot_checked_with(1, true), None);

        heap.queue_texture(1, true, false, 10);
        assert_eq!(heap.marks.len(), 1);
        let w1 = heap.texture_slot_write(1).unwrap();
        heap.texture_slot_done(1, w1, Some((12, 8192)));
        assert_eq!(heap.marks.mapped_count(), 1);
        assert_eq!(heap.texture_slot_mapped_with(1, true), 8192);

        heap.texture_slot_recheck(1, w1, 15, (0x4000, 16384), 0xCAFE, 1, 12);
        assert_eq!(heap.marks.mapped_count(), 0);
        assert_eq!(heap.marks.checked_count(), 1);
        assert_eq!(heap.texture_slot_mapped_with(1, true), 0);
        assert_eq!(heap.texture_slot_checked_with(1, true), Some((0x4000, 16384, 0xCAFE, 1, 12)));

        heap.texture_slot_done(1, w1, None);
        assert_eq!(heap.marks.len(), 0);
        assert_eq!(heap.marks.checked_count(), 0);
        assert_eq!(heap.texture_slot_checked_with(1, true), None);
    }

    /// Contention timing microbenchmark modelling BOAT SPIN (~45,000 `WRITE`
    /// record notes / 5 s across 4 recording/sync threads contending with 2
    /// texture-pass threads scanning ~2,500 active entries).
    /// Run via build lane:
    /// `test -p victory-gpu --release --lib bench_texture_queue_lock_contention -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_texture_queue_lock_contention() {
        let Some(heap) = HostHeap::new(false, 8192) else {
            return; // no host GPU
        };
        // Pre-populate 2,500 active entries (1,000 recheck, 1,000 waiting, 500 fresh)
        // matching the steady-state BOAT SPIN queue census.
        for slot in 0..2500u32 {
            heap.queue_texture(slot, true, false, 10);
        }
        let mut init_told = Vec::with_capacity(2000);
        for slot in 0..1000u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            init_told.push((slot, w, 10, Told::Recheck(10 + u64::from(slot % 4), (0x1000 * u64::from(slot + 1), 4096), 0xABCD + u64::from(slot), 1, 10)));
        }
        for slot in 1000..2000u32 {
            let w = heap.texture_slot_write(slot).unwrap();
            init_told.push((slot, w, 10, Told::Later(10, 4)));
        }
        heap.texture_slots_told(&mut init_told);

        const WRITERS: u32 = 4;
        const WRITER_BURSTS: u32 = 300;
        const BURST_SLOTS: u32 = 128; // 4 * 300 * 128 = 153,600 record notes
        const READERS: u32 = 2;
        const READER_PASSES: u32 = 400; // 800 DUE scans (~2.5x a 5 s window)

        let run_case = |label: &str, opt: bool| -> (f64, u64, u64, u64, f64, f64) {
            // Reset QUEUE_LOCK counters before measurement.
            for row in &super::super::QUEUE_LOCK {
                for cell in row {
                    cell.store(0, Ordering::Relaxed);
                }
            }
            let started = std::time::Instant::now();
            std::thread::scope(|s| {
                for w in 0..WRITERS {
                    let heap = &heap;
                    s.spawn(move || {
                        let base = 2500 + w * 1024;
                        let mut batch = QueueBatch { limit_override: QueueBatch::LIMIT_OPT, ..Default::default() };
                        for b in 0..WRITER_BURSTS {
                            let frame = 100 + u64::from(b);
                            for k in 0..BURST_SLOTS {
                                let slot = base + ((b * 37 + k) & 1023);
                                let tex = k % 5 != 0;
                                if opt {
                                    heap.queue_texture_inner(slot, tex, false, frame, Some(&mut batch));
                                } else {
                                    heap.queue_texture_inner(slot, tex, false, frame, None);
                                }
                            }
                            if opt {
                                batch.flush(heap);
                            }
                        }
                    });
                }
                for r in 0..READERS {
                    let heap = &heap;
                    s.spawn(move || {
                        let mut total_due = 0usize;
                        for p in 0..READER_PASSES {
                            let frame = 100 + u64::from(p / 2);
                            let (order, _, _) = heap.texture_slots_due_known_with(frame, 4096, opt);
                            total_due += order.len();
                            // Model per-pass mapped/checked reads.
                            for k in 0..8u32 {
                                let idx = (r * 16 + k) % 2500;
                                let _ = heap.texture_slot_mapped_with(idx, opt);
                            }
                        }
                        std::hint::black_box(total_due);
                    });
                }
            });
            let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
            let takes_write = super::super::QUEUE_LOCK[0][super::super::queue_site::WRITE].load(Ordering::Relaxed);
            let takes_due = super::super::QUEUE_LOCK[0][super::super::queue_site::DUE].load(Ordering::Relaxed);
            let takes_tell = super::super::QUEUE_LOCK[0][super::super::queue_site::TELL].load(Ordering::Relaxed);
            let total_takes: u64 = super::super::QUEUE_LOCK[0].iter().map(|c| c.load(Ordering::Relaxed)).sum();
            let total_wait_ms: f64 = super::super::QUEUE_LOCK[1].iter().map(|c| c.load(Ordering::Relaxed)).sum::<u64>() as f64 / 1e6;
            let due_hold_ms: f64 = super::super::QUEUE_LOCK[2][super::super::queue_site::DUE].load(Ordering::Relaxed) as f64 / 1e6;
            println!(
                "[{label}] wall={wall_ms:.2} ms | takes={total_takes} (WRITE={takes_write}, DUE={takes_due}, TELL={takes_tell}) | wait={total_wait_ms:.2} ms | DUE_hold={due_hold_ms:.2} ms"
            );
            (wall_ms, total_takes, takes_write, takes_due, total_wait_ms, due_hold_ms)
        };

        // Warm up once, then compare baseline vs optimized.
        let _ = run_case("warmup-off", false);
        let base = run_case("baseline-OFF", false);
        let opt = run_case("snapshot-ON ", true);
        let take_reduction = 100.0 * (1.0 - (opt.1 as f64 / base.1.max(1) as f64));
        let wait_reduction = 100.0 * (1.0 - (opt.4 / base.4.max(1e-6)));
        println!(
            "RESULT: wall {:.2} -> {:.2} ms ({:.2}x) | takes {} -> {} (-{:.1}%) | wait {:.2} -> {:.2} ms (-{:.1}%) | DUE_hold {:.2} -> {:.2} ms",
            base.0, opt.0, base.0 / opt.0.max(1e-6), base.1, opt.1, take_reduction, base.4, opt.4, wait_reduction, base.5, opt.5
        );
        assert!(opt.1 < base.1 / 5, "expected >5x fewer lock acquisitions: base={} opt={}", base.1, opt.1);
    }
}

#[cfg(all(test, windows))]
mod tex_pub_batch_tests {
    use super::*;

    fn make_placed_tex_view(address: u64, width: u32, height: u32) -> View {
        // R8G8B8A8_UNORM (format 28), Texture2D (dim 3 in ResourceDesc, dim 4 in SRV desc),
        // 1 mip, 1 array slice, 1 sample.
        let resource: [u32; 14] = [
            3,              // dimension = Texture2D
            0,              // filler
            0, 0,           // alignment
            width, 0,       // width (u64)
            height,         // height
            1 | (1 << 16),  // depth_or_array = 1, mip_levels = 1
            28,             // DXGI_FORMAT_R8G8B8A8_UNORM
            1, 0,           // sample count = 1, quality = 0
            0,              // layout
            0,              // flags
            0,              // filler
        ];
        let mut desc = [0u32; 16];
        // [format=28, dim=4 (TEXTURE2D), mapping=5768, pad=0, most_detailed=0, mips=1, plane=0, min_lod=0]
        desc[0] = 28;
        desc[1] = 4;
        desc[2] = 5768;
        desc[5] = 1;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        View::Placed(false, resource, desc)
    }

    #[test]
    fn tex_pub_batch_defaults_off_when_unset() {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "descriptor::host::tex_pub_batch_tests::tex_pub_batch_default_off_child", "--nocapture"])
            .env_remove("VICTORY_TEX_PUB_BATCH");
        let output = command.output().expect("spawn default-off check");
        assert!(
            output.status.success(),
            "default-off check failed: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn tex_pub_batch_default_off_child() {
        if std::env::var_os("VICTORY_TEX_PUB_BATCH").is_some() {
            return;
        }
        assert!(!tex_pub_batch(), "VICTORY_TEX_PUB_BATCH must default off when unset");
        if let Some(heap) = HostHeap::new_with(false, 8, Some(32), Some(8)) {
            assert!(
                heap.template_state.is_empty(),
                "template_state must not allocate when switch is off"
            );
        }
    }

    #[test]
    fn tex_pub_batch_published_slots_and_gpu_readback_both_modes() {
        for enabled in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--test-threads=1",
                "--exact",
                "descriptor::host::tex_pub_batch_tests::tex_pub_batch_gpu_fixture",
                "--nocapture",
            ]);
            if enabled {
                command.env("VICTORY_TEX_PUB_BATCH", "1");
            } else {
                command.env_remove("VICTORY_TEX_PUB_BATCH");
            }
            let output = command.output().expect("run tex_pub_batch_gpu_fixture");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "tex_pub_batch={enabled} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }

    #[test]
    fn tex_pub_batch_gpu_fixture() {
        use crate::descriptor::{HEAP_IIDS, HeapDesc, Placement, SHADER_VISIBLE, VIEWS_KIND, create_heap, release};
        use crate::indirect::tests::WarpHarness;
        use crate::object::{S_OK, This};
        use windows::core::{Interface, s};

        #[repr(C)]
        struct Extended(HeapDesc, Placement);
        struct TitleHeap(This);
        impl Drop for TitleHeap {
            fn drop(&mut self) {
                release(self.0);
            }
        }

        let Some(device) = host() else {
            eprintln!("no host GPU; skipped");
            return;
        };
        let Some(host_heap) = HostHeap::new(false, 32) else {
            eprintln!("no host heap; skipped");
            return;
        };
        let extended = Extended(
            HeapDesc { kind: VIEWS_KIND, count: 32, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: 0, size: 0 },
        );
        let mut raw = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut raw), S_OK);
        let title = TitleHeap(raw);
        let guest = crate::descriptor::heap(title.0);
        assert!(guest.host.set(Some(host_heap)).is_ok());
        let heap = guest.host().expect("host heap");

        // Four distinct textures backed by live aligned memory; 16 slots share them (4 slots each)
        // so both distinct-resource binding and same-resource SRV cache reuse are exercised.
        let dims: [(u32, u32); 4] = [(16, 16), (32, 24), (64, 32), (128, 64)];
        let backings: Vec<Vec<u8>> = dims
            .iter()
            .map(|&(w, h)| vec![0x5Au8; (w * h * 4) as usize + 4096])
            .collect();
        let addresses: Vec<u64> = backings
            .iter()
            .map(|b| (b.as_ptr() as u64).next_multiple_of(4096))
            .collect();

        // Create backing host textures up front so `make` / `stage_make` binds real ID3D12Resources.
        let mut expected_host_tex: Vec<ID3D12Resource> = Vec::new();
        for (i, &(w, h)) in dims.iter().enumerate() {
            let view = make_placed_tex_view(addresses[i], w, h);
            let Some(View::Shader(res, _)) = placed_texture(&view) else {
                panic!("placed_texture failed for texture {i}");
            };
            let copy = crate::resource::host_copy(res as This).expect("host_copy for placed texture");
            expected_host_tex.push(copy.texture.clone());
        }

        // Record 16 texture slots (4 per texture).
        let mut keys = Vec::new();
        for slot in 0u32..16 {
            let tex_idx = (slot % 4) as usize;
            let (w, h) = dims[tex_idx];
            let handle = guest.handle(slot).expect("handle");
            crate::descriptor::record(handle, make_placed_tex_view(addresses[tex_idx], w, h));
            let key = record_key(handle);
            assert_ne!(key, 0);
            keys.push(key);
        }

        // Compute shader verifying Texture2D::GetDimensions(0, w, h, levels) on the real GPU.
        let mut harness = WarpHarness::on(false).expect("hardware GPU fixture");
        let shader = r#"
            Texture2D<float4> tex : register(t0);
            RWByteAddressBuffer result : register(u0);
            [RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
            [numthreads(1,1,1)] void main() {
                uint w, h, levels;
                tex.GetDimensions(0, w, h, levels);
                result.Store3(0, uint3(w, h, levels));
            }
        "#;
        let code = crate::host::compile(shader, s!("main"), s!("cs_5_1")).unwrap();
        let (root, pso, output, readback) = unsafe {
            let root: ID3D12RootSignature = harness.device.CreateRootSignature(0, &code).unwrap();
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = harness.device.CreateComputePipelineState(&desc).unwrap();
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            let output = harness.default_uav(4096);
            let readback = device.read_back_buffer(4096).unwrap();
            (root, pso, output, readback)
        };
        let read_dims = |harness: &mut WarpHarness, slots: std::ops::Range<u32>| -> Vec<[u32; 3]> {
            unsafe {
                let gpu = output.GetGPUVirtualAddress();
                harness.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                harness.list.SetComputeRootSignature(&root);
                harness.list.SetPipelineState(&pso);
                for (i, slot) in slots.clone().enumerate() {
                    harness.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(slot));
                    harness.list.SetComputeRootUnorderedAccessView(1, gpu + (i as u64) * 16);
                    harness.list.Dispatch(1, 1, 1);
                }
                harness.list.ResourceBarrier(&[crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                harness.list.CopyBufferRegion(&readback, 0, &output, 0, (slots.len() as u64) * 16);
                harness.list.ResourceBarrier(&[crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
                harness.submit_and_wait();
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let raw = std::slice::from_raw_parts(mapped.cast::<[u32; 4]>(), slots.len());
                let out: Vec<[u32; 3]> = raw.iter().map(|r| [r[0], r[1], r[2]]).collect();
                readback.Unmap(0, None);
                out
            }
        };

        // 1. Publish via show_after (batched when switch is on, unbatched when off).
        let list = device.new_list().expect("host list");
        let hits_before = TEX_PUB_STATS[0].load(Ordering::Relaxed);
        let reused_before = TEX_PUB_STATS[2].load(Ordering::Relaxed);
        let batches_before = TEX_PUB_STATS[3].load(Ordering::Relaxed);
        if tex_pub_batch() {
            let mut batch = PublishBatch::new(heap, &list);
            for slot in 0u32..16 {
                let handle = guest.handle(slot).unwrap();
                batch.show_after(slot, handle, Some(keys[slot as usize]));
            }
            batch.flush_neutrals();
            // Second show_after while still neutral must reuse the template with zero copies.
            for slot in 0u32..4 {
                let handle = guest.handle(slot).unwrap();
                batch.show_after(slot, handle, Some(keys[slot as usize]));
            }
            batch.flush_neutrals();
            batch.flush_flips();
            batch.flush_queue();
        } else {
            for slot in 0u32..16 {
                let handle = guest.handle(slot).unwrap();
                heap.texture_slot_show_after(&list, slot, handle, Some(keys[slot as usize]));
            }
        }

        // Before flip: every slot holds neutral (1x1x1 on the GPU).
        let neutral_tex = neutral().expect("neutral texture");
        for slot in 0u32..16 {
            assert_eq!(heap.made.get(slot), Some(0));
            assert_eq!(heap.shows(slot, neutral_tex), Some(true));
        }
        assert_eq!(read_dims(&mut harness, 0..16), vec![[1, 1, 1]; 16]);
        if tex_pub_batch() {
            assert!(
                TEX_PUB_STATS[2].load(Ordering::Relaxed) >= reused_before + 4,
                "repeated neutral show_after should reuse template"
            );
        }

        // Test bake promotion + partial restore on pending list flips before simulating completion.
        assert!(heap.needs_gpu_settle_for_bake());
        let drained = heap.take_pending_list_flips();
        assert!(drained.len() >= 16);
        for item in drained {
            heap.restore_pending_list_flip(item);
        }
        assert!(heap.needs_gpu_settle_for_bake());
        // Simulate submission completing: move pending flips into FLIPS with `after <= finished`.
        let pending = heap.take_pending_list_flips();
        let finished = crate::host::submissions().1;
        {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for mut p in pending {
                p.flip.after = finished;
                flips.push(p.flip);
            }
        }

        // 2. Flip all 16 slots and verify CPU state + GPU readback dimensions.
        let flipped = heap.texture_slots_flip();
        assert_eq!(flipped, 16, "all 16 unique slots must flip");
        for slot in 0u32..16 {
            let tex_idx = (slot % 4) as usize;
            assert_eq!(heap.made.get(slot), Some(keys[slot as usize]));
            assert_eq!(
                heap.shows(slot, &expected_host_tex[tex_idx]),
                Some(true),
                "slot {slot} must point at texture {tex_idx}"
            );
            if tex_pub_batch() {
                assert_eq!(
                    heap.quick[slot as usize].load(Ordering::Acquire),
                    keys[slot as usize],
                    "quick mirror key must be restored after flip"
                );
            }
        }
        let expected_dims: Vec<[u32; 3]> = (0..16).map(|s| [dims[s % 4].0, dims[s % 4].1, 1]).collect();
        assert_eq!(read_dims(&mut harness, 0..16), expected_dims);
        if tex_pub_batch() {
            // 16 slots across 4 unique textures => at least 12 SRV cache hits.
            assert!(
                TEX_PUB_STATS[0].load(Ordering::Relaxed) >= hits_before + 12,
                "expected >= 12 SRV cache hits across 16 slots sharing 4 textures"
            );
            assert!(
                TEX_PUB_STATS[3].load(Ordering::Relaxed) > batches_before,
                "expected batched CopyDescriptors calls"
            );
        }

        // 3. Verify texture_views_remade preserves right resources on the GPU.
        RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(addresses[1]);
        let remade = heap.texture_views_remade();
        assert_eq!(remade, 4, "4 slots view texture 1");
        assert_eq!(read_dims(&mut harness, 0..16), expected_dims);

        // 4. Verify publish_uploaded_slots_batch on slots 16..24.
        let mut bake_items = Vec::new();
        for slot in 16u32..24 {
            let tex_idx = (slot % 4) as usize;
            let (w, h) = dims[tex_idx];
            let handle = guest.handle(slot).unwrap();
            crate::descriptor::record(handle, make_placed_tex_view(addresses[tex_idx], w, h));
            let (_, key) = heap.prepare_bake_slot(slot, handle).expect("prepare bake slot");
            bake_items.push((slot, handle, key));
        }
        let pub_count = heap.publish_uploaded_slots_batch(&bake_items);
        assert_eq!(pub_count, 8);
        let expected_bake_dims: Vec<[u32; 3]> = (16..24).map(|s| [dims[s % 4].0, dims[s % 4].1, 1]).collect();
        assert_eq!(read_dims(&mut harness, 16..24), expected_bake_dims);
        for &(slot, _, key) in &bake_items {
            let tex_idx = (slot % 4) as usize;
            assert_eq!(heap.shows(slot, &expected_host_tex[tex_idx]), Some(true));
            if tex_pub_batch() {
                assert_eq!(heap.quick[slot as usize].load(Ordering::Acquire), key);
            }
        }

        // 5. Verify mirror() and make_null() reuse templates and preserve correctness.
        let slot_m = 24u32;
        let handle_m = guest.handle(slot_m).unwrap();
        crate::descriptor::record(handle_m, make_placed_tex_view(addresses[2], dims[2].0, dims[2].1));
        assert!(heap.mirror(slot_m, handle_m, true).is_some());
        assert_eq!(heap.shows(slot_m, &expected_host_tex[2]), Some(true));
        assert_eq!(read_dims(&mut harness, 24..25), vec![[dims[2].0, dims[2].1, 1]]);
        assert!(heap.texture_slot_made_from(slot_m, handle_m));
        heap.make_null(slot_m);
        assert!(heap.kept_in(slot_m).is_none());
        let null_reuse_before = TEX_PUB_STATS[2].load(Ordering::Relaxed);
        heap.make_null(slot_m);
        if tex_pub_batch() {
            assert_eq!(
                TEX_PUB_STATS[2].load(Ordering::Relaxed),
                null_reuse_before + 1,
                "second make_null on already-null slot must reuse template"
            );
        }
        // Keep `expected_host_tex` and `backings` alive past GPU work.
        assert_eq!(expected_host_tex[0].as_raw() != expected_host_tex[1].as_raw(), true);
        drop(backings);
    }

    /// CPU microbenchmark comparing texture publishing with `VICTORY_TEX_PUB_BATCH`
    /// off vs on (4,096 slots across 256 textures: neutral `show_after`, repeated
    /// neutral reuse, batched `flip` + `texture_slots_flip`, `texture_views_remade`,
    /// and `mirror` hits). Run with:
    /// `cargo test -p victory-gpu --release --lib tex_pub_batch_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn tex_pub_batch_timing() {
        for enabled in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--test-threads=1",
                "--exact",
                "descriptor::host::tex_pub_batch_tests::tex_pub_batch_timing_child",
                "--ignored",
                "--nocapture",
            ]);
            if enabled {
                command.env("VICTORY_TEX_PUB_BATCH", "1");
            } else {
                command.env_remove("VICTORY_TEX_PUB_BATCH");
            }
            let output = command.output().expect("run tex_pub_batch_timing_child");
            eprint!("{}", String::from_utf8_lossy(&output.stdout));
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            assert!(output.status.success(), "timing child failed for enabled={enabled}");
        }
    }

    #[test]
    #[ignore]
    fn tex_pub_batch_timing_child() {
        use crate::descriptor::{HEAP_IIDS, HeapDesc, Placement, SHADER_VISIBLE, VIEWS_KIND, create_heap, release};
        use crate::object::{S_OK, This};

        #[repr(C)]
        struct Extended(HeapDesc, Placement);
        struct TitleHeap(This);
        impl Drop for TitleHeap {
            fn drop(&mut self) {
                release(self.0);
            }
        }

        const SLOTS: u32 = 4096;
        const TEX_COUNT: usize = 256;
        const ROUNDS: usize = 8;

        let Some(device) = host() else {
            eprintln!("no host GPU; skipped");
            return;
        };
        let Some(host_heap) = HostHeap::new(false, SLOTS) else {
            eprintln!("no host heap; skipped");
            return;
        };
        let extended = Extended(
            HeapDesc { kind: VIEWS_KIND, count: SLOTS, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: 0, size: 0 },
        );
        let mut raw = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut raw), S_OK);
        let title = TitleHeap(raw);
        let guest = crate::descriptor::heap(title.0);
        assert!(guest.host.set(Some(host_heap)).is_ok());
        let heap = guest.host().expect("host heap");

        // 256 distinct 16x16 placed textures mapped across 4,096 slots (16 slots each).
        let backing = vec![0x3Cu8; TEX_COUNT * 4096 + 4096];
        let base_addr = (backing.as_ptr() as u64).next_multiple_of(4096);
        let mut addrs = Vec::with_capacity(TEX_COUNT);
        for i in 0..TEX_COUNT {
            let addr = base_addr + (i as u64) * 4096;
            addrs.push(addr);
            let view = make_placed_tex_view(addr, 16, 16);
            if let Some(View::Shader(res, _)) = placed_texture(&view) {
                let _ = crate::resource::host_copy(res as This);
            }
        }
        let mut keys = Vec::with_capacity(SLOTS as usize);
        for slot in 0..SLOTS {
            let handle = guest.handle(slot).unwrap();
            crate::descriptor::record(handle, make_placed_tex_view(addrs[slot as usize % TEX_COUNT], 16, 16));
            keys.push(record_key(handle));
        }

        // Warm up static heaps once before timing.
        let list = device.new_list().unwrap();
        let on = tex_pub_batch();
        let mut show_after_ns = 0u128;
        let mut flip_ns = 0u128;
        let mut mirror_ns = 0u128;
        let mut remade_ns = 0u128;

        for round in 0..ROUNDS {
            // Reset slots to made=0 before each round (simulating newly streamed/overwritten slots).
            for slot in 0..SLOTS {
                let _g = heap.made.lock(slot);
                heap.quick_is(slot, 0);
                heap.made.set(slot, 0);
                if round % 2 == 0 {
                    heap.set_template(slot, TID_NONE);
                }
            }
            // Measure show_after + flip registration.
            let t0 = std::time::Instant::now();
            if on {
                let mut batch = PublishBatch::new(heap, &list);
                for slot in 0..SLOTS {
                    let handle = guest.handle(slot).unwrap();
                    batch.show_after(slot, handle, Some(keys[slot as usize]));
                }
                batch.flush_neutrals();
                batch.flush_flips();
                batch.flush_queue();
            } else {
                for slot in 0..SLOTS {
                    let handle = guest.handle(slot).unwrap();
                    heap.texture_slot_show_after(&list, slot, handle, Some(keys[slot as usize]));
                }
            }
            show_after_ns += t0.elapsed().as_nanos();

            // Promote pending flips into FLIPS (simulating submit completion).
            let pending = heap.take_pending_list_flips();
            let finished = crate::host::submissions().1;
            {
                let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
                for mut p in pending {
                    p.flip.after = finished;
                    flips.push(p.flip);
                }
            }

            // Measure texture_slots_flip.
            let t1 = std::time::Instant::now();
            let flipped = heap.texture_slots_flip();
            flip_ns += t1.elapsed().as_nanos();
            assert_eq!(flipped, SLOTS as usize);

            // Measure post-flip mirror lookups (tests quick_is restoration!).
            let t2 = std::time::Instant::now();
            for slot in 0..SLOTS {
                let handle = guest.handle(slot).unwrap();
                let _ = heap.mirror(slot, handle, true);
            }
            mirror_ns += t2.elapsed().as_nanos();

            // Measure texture_views_remade across 64 textures (1,024 slots).
            {
                let mut reshown = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                for &addr in &addrs[..64] {
                    reshown.push(addr);
                }
            }
            let t3 = std::time::Instant::now();
            let remade = heap.texture_views_remade();
            remade_ns += t3.elapsed().as_nanos();
            assert_eq!(remade, 64 * (SLOTS as usize / TEX_COUNT));
        }

        let total_slots = (SLOTS as usize * ROUNDS) as f64;
        let remade_slots = (64 * (SLOTS as usize / TEX_COUNT) * ROUNDS) as f64;
        let total_ms = (show_after_ns + flip_ns + mirror_ns + remade_ns) as f64 / 1e6;
        println!(
            "VICTORY_TEX_PUB_BATCH={}: total={:.2} ms | show_after={:.2} ms ({:.2} us/slot) | flip={:.2} ms ({:.2} us/slot) | post_flip_mirror={:.2} ms ({:.2} us/slot) | remade={:.2} ms ({:.2} us/slot) | stats={:?}",
            u8::from(on),
            total_ms,
            show_after_ns as f64 / 1e6,
            (show_after_ns as f64 / 1e3) / total_slots,
            flip_ns as f64 / 1e6,
            (flip_ns as f64 / 1e3) / total_slots,
            mirror_ns as f64 / 1e6,
            (mirror_ns as f64 / 1e3) / total_slots,
            remade_ns as f64 / 1e6,
            (remade_ns as f64 / 1e3) / remade_slots,
            TEX_PUB_STATS.each_ref().map(|a| a.load(Ordering::Relaxed)),
        );
        drop(backing);
    }

    /// Verifies that:
    /// 1) When an ahead upload is aborted (`VICTORY_VRAM_TIGHT=1`), queuing the
    ///    slot via `queue_aborted_ahead` + `texture_slots_aborted_ahead` wakes
    ///    it immediately AND clears `FLAG_CHECKED` so an armed `Recheck` cannot
    ///    retire the still-neutral (or still-low-res) slot as `UNCHANGED`.
    /// 2) When VRAM is full, `texture_slot_release_other_on_full` releases a
    ///    different-scene texture pinned by `keep_shown` (breaking the cutscene
    ///    transition deadlock), while keeping a same-texture low-res mip
    ///    visible during a character clothing high-res mip upgrade (`Kin::Same`).
    #[test]
    fn cutscene_abort_wake_and_release_other_preserve_same_texture_cloth_mip() {
        use crate::descriptor::{HEAP_IIDS, HeapDesc, Placement, SHADER_VISIBLE, VIEWS_KIND, create_heap, release};
        use crate::object::{S_OK, This};

        #[repr(C)]
        struct Extended(HeapDesc, Placement);
        struct TitleHeap(This);
        impl Drop for TitleHeap {
            fn drop(&mut self) {
                release(self.0);
            }
        }

        let Some(_device) = host() else { return };
        let Some(host_heap) = HostHeap::new(false, 64) else { return };
        let extended = Extended(
            HeapDesc { kind: VIEWS_KIND, count: 64, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: 0, size: 0 },
        );
        let mut raw = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut raw), S_OK);
        let title = TitleHeap(raw);
        let guest = crate::descriptor::heap(title.0);
        assert!(guest.host.set(Some(host_heap)).is_ok());
        let heap = guest.host().expect("host heap");

        // Part 1: aborted ahead slot with an armed Recheck must become due and clear checked state.
        let backing = vec![0x44u8; 4 * 65536 + 4096];
        let base = (backing.as_ptr() as u64).next_multiple_of(4096);
        let addr_prison = base;
        let addr_paradise = base + 65536;
        let addr_cloth = base + 2 * 65536;

        let handle7 = guest.handle(7).unwrap();
        crate::descriptor::record(handle7, make_placed_tex_view(addr_paradise, 16, 16));
        let key7 = record_key(handle7);
        heap.queue_texture(7, true, false, 10);
        let w7 = heap.texture_slot_write(7).unwrap();
        heap.texture_slot_recheck(7, w7, 14, (addr_paradise, 4096), 0x1234, 0, 10);
        assert!(heap.texture_slot_checked(7).is_some(), "recheck must be armed before abort");
        queue_aborted_ahead(std::ptr::from_ref(heap) as usize, 7, handle7, key7);
        assert_eq!(heap.texture_slots_aborted_ahead(11), 1);
        assert!(
            heap.texture_slot_checked(7).is_none(),
            "aborted ahead wake must clear FLAG_CHECKED so Recheck cannot retire neutral/low-res slot"
        );
        let (due, _, _) = heap.texture_slots_due_known(11, 64);
        assert!(due.iter().any(|&(idx, _)| idx == 7), "aborted ahead slot must be immediately due at frame 11");

        // Part 2a: different texture in slot 10 (`tex_prison` -> `tex_paradise`) is released on VRAM full.
        let handle10 = guest.handle(10).unwrap();
        let prison_view = make_placed_tex_view(addr_prison, 16, 16);
        if let Some(View::Shader(res, _)) = placed_texture(&prison_view) {
            let _ = crate::resource::host_copy(res as This);
        }
        crate::descriptor::record(handle10, prison_view);
        let _ = heap.mirror(10, handle10, true);
        let prison_key = record_key(handle10);
        assert_eq!(heap.made.get(10), Some(prison_key));

        let paradise_view = make_placed_tex_view(addr_paradise, 16, 16);
        crate::descriptor::record(handle10, paradise_view);
        assert!(
            heap.texture_slot_release_other_on_full(10, handle10),
            "stale Lucia-prison texture pinned in overwritten Paradise slot must release on VRAM full"
        );
        assert_eq!(heap.made.get(10), Some(0), "released slot resets made to 0 so old HostTexture can evict");

        // Part 2b: same texture mip upgrade in slot 11 (`first_mip = 2` -> `first_mip = 0`) is KEPT visible.
        let make_cloth = |first_mip: u32| {
            let mut v = make_placed_tex_view(addr_cloth, 64, 64);
            if let View::Placed(_, ref mut res, ref mut desc) = v {
                res[7] = 1 | (5 << 16); // 5 mips
                desc[4] = first_mip;
                desc[5] = 5 - first_mip;
            }
            v
        };
        let handle11 = guest.handle(11).unwrap();
        let cloth_low = make_cloth(2);
        if let Some(View::Shader(res, _)) = placed_texture(&cloth_low) {
            let _ = crate::resource::host_copy(res as This);
        }
        crate::descriptor::record(handle11, cloth_low);
        let _ = heap.mirror(11, handle11, true);
        let cloth_low_key = record_key(handle11);
        assert_eq!(heap.made.get(11), Some(cloth_low_key));

        crate::descriptor::record(handle11, make_cloth(0));
        assert!(
            !heap.texture_slot_release_other_on_full(11, handle11),
            "same-texture high-res cloth mip upgrade must keep showing low-res copy instead of flashing neutral"
        );
        assert_eq!(heap.made.get(11), Some(cloth_low_key));
        drop(backing);
    }

    #[test]
    fn list_views_excludes_tlas_views_only_when_rt_shadow_fix_enabled() {
        let mut tlas_desc = [0u32; 10];
        tlas_desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        tlas_desc[4] = 0x1234_5600;
        tlas_desc[5] = 0x0000_0001;
        let tlas_view = View::Shader(0, Some(tlas_desc));
        assert_eq!(tlas_view_va(&tlas_view), Some(0x1_1234_5600));

        let mut tex_desc = [0u32; 10];
        tex_desc[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
        let tex_view = View::Shader(0, Some(tex_desc));
        assert_eq!(tlas_view_va(&tex_view), None);

        let cbv_view = View::Constant(0x1000, 256);

        // Unset (false): today's rel/v2.2-rt-tester behavior untouched.
        assert!(list_views_skips_view(&cbv_view, false));
        assert!(!list_views_skips_view(&tlas_view, false));
        assert!(!list_views_skips_view(&tex_view, false));

        // VICTORY_RT_SHADOW_FIX=1 (true): TLAS views excluded from per-list cache.
        assert!(list_views_skips_view(&cbv_view, true));
        assert!(list_views_skips_view(&tlas_view, true));
        assert!(!list_views_skips_view(&tex_view, true));
    }

    /// `Slots::all_of_into` bitmask path matches `Slots::all(|s| s % 16 == part)`
    /// bit-for-bit across all 16 parts on a 606,783-slot heap and is significantly faster.
    #[test]
    fn ihf_slots_all_mod16_into_matches_and_beats_generic_all() {
        const COUNT: usize = 606_783;
        let slots = Slots::new(COUNT);
        // Populate ~75,000 realistic buffer slots across the heap.
        let mut seed = 0x7654_3210_abcd_ef01u64;
        for _ in 0..75_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            slots.put((seed as usize % COUNT) as u32);
        }
        let mut buf = Vec::new();
        for part in 0..16u32 {
            let expected = slots.all(|s| s % 16 == part);
            slots.all_of_into(part, 16, &mut buf);
            assert_eq!(buf, expected, "part {part} mismatch");
        }
        // Also verify non-16 fallback.
        let expected7 = slots.all(|s| s % 7 == 3);
        slots.all_of_into(3, 7, &mut buf);
        assert_eq!(buf, expected7);

        // Microbenchmark: 16 passes (1 full HEAP_ROUND).
        let t0 = std::time::Instant::now();
        let mut sum0 = 0usize;
        for p in 0..16u32 {
            sum0 += slots.all(|s| s % 16 == p).len();
        }
        let std_ns = t0.elapsed().as_nanos();

        let t1 = std::time::Instant::now();
        let mut sum1 = 0usize;
        for p in 0..16u32 {
            slots.all_of_into(p, 16, &mut buf);
            sum1 += buf.len();
        }
        let fast_ns = t1.elapsed().as_nanos();
        assert_eq!(sum0, sum1);
        eprintln!(
            "Slots::all_of_into(mod 16, 16 passes over 606k heap): std={:.2} us, fast={:.2} us ({:.2}x)",
            std_ns as f64 / 1e3,
            fast_ns as f64 / 1e3,
            std_ns as f64 / fast_ns.max(1) as f64
        );
    }

    /// `Spans::slots_in_many` and `Spans::slots_holding_many` return exact
    /// identical slot sets to `slots_in` / `slots_holding` over randomized
    /// placed texture spans and BOAT-scale remap range bursts.
    #[test]
    fn ihf_spans_many_matches_per_range_and_beats_it() {
        let mut spans = Spans::default();
        let mut seed = 0xfeed_face_dead_c0deu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Insert 4,000 placed texture spans with varying sizes & first-mip reaches.
        let base = 0x1_0000_0000u64;
        for i in 0..4_000u32 {
            let start = base + u64::from(i) * 0x1_0000;
            let len = 0x4000 + (next() % 4) * 0x4000;
            let _ = spans.note(i * 2, start, start + len, true);
            if i % 3 == 0 {
                let _ = spans.note(i * 2 + 1, start, start + len, true);
                spans.shows(i * 2 + 1, 1, start + len / 2);
            }
        }
        // Build 2,000 sorted disjoint ranges (including before-first, inside, exact-start, past-last).
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(2000);
        ranges.push((0x1000, 0x2000)); // strictly before first span
        for r in 0..1998u64 {
            let s = base + r * 0x2_0000 + (next() % 3) * 0x2000;
            let e = s + 0x1000 + (next() % 5) * 0x1000;
            ranges.push((s, e));
        }
        ranges.push((base + 5000 * 0x1_0000, base + 5000 * 0x1_0000 + 0x4000)); // strictly past last
        join(&mut ranges);

        let mut expected_in: Vec<u32> = ranges.iter().flat_map(|&(s, e)| spans.slots_in(s, e)).collect();
        let mut actual_in: Vec<u32> = Vec::new();
        spans.slots_in_many(&ranges, &mut actual_in);
        assert_eq!(actual_in, expected_in, "slots_in_many diverged from slots_in");
        expected_in.sort_unstable();
        expected_in.dedup();
        assert!(!expected_in.is_empty());

        let expected_hold: Vec<u32> = ranges.iter().flat_map(|&(s, e)| spans.slots_holding(s, e)).collect();
        let mut actual_hold: Vec<u32> = Vec::new();
        spans.slots_holding_many(&ranges, &mut actual_hold);
        assert_eq!(actual_hold, expected_hold, "slots_holding_many diverged from slots_holding");

        // Microbenchmark: 100 passes of 2,000 ranges (BOAT 5s remap burst scale).
        let t0 = std::time::Instant::now();
        let mut c0 = 0usize;
        for _ in 0..100 {
            let v: Vec<u32> = ranges.iter().flat_map(|&(s, e)| spans.slots_in(s, e)).collect();
            c0 += v.len();
        }
        let std_ns = t0.elapsed().as_nanos();

        let t1 = std::time::Instant::now();
        let mut c1 = 0usize;
        let mut buf = Vec::new();
        for _ in 0..100 {
            buf.clear();
            spans.slots_in_many(&ranges, &mut buf);
            c1 += buf.len();
        }
        let fast_ns = t1.elapsed().as_nanos();
        assert_eq!(c0, c1);
        eprintln!(
            "Spans::slots_in_many (100 x {} ranges over 4k spans): std={:.2} us, fast={:.2} us ({:.2}x)",
            ranges.len(),
            std_ns as f64 / 1e3,
            fast_ns as f64 / 1e3,
            std_ns as f64 / fast_ns.max(1) as f64
        );
    }
}

#[cfg(test)]
mod texflicker_sync_desc_tests {
    use super::*;

    #[test]
    fn texflicker_sync_switches_default_off_when_unset() {
        assert!(!desc_defer_clear());
        assert!(!keep_shown_safe());
        assert_eq!(parse_neutral_alpha(None), 0x80);
    }

    #[test]
    fn texflicker_sync_deferred_clear_queue_orders_dedups_and_purges() {
        let mut q = DeferredClearQueue::default();
        let a = DeferredClear {
            after: 10,
            index: 5,
            handle: 0x1000,
            expected_key: 100,
            epoch: 1,
            stale_unmake: false,
        };
        let b = DeferredClear {
            after: 12,
            index: 6,
            handle: 0,
            expected_key: 200,
            epoch: 3,
            stale_unmake: true,
        };
        let out_of_order = DeferredClear {
            after: 9,
            index: 7,
            handle: 0x2000,
            expected_key: 300,
            epoch: 5,
            stale_unmake: false,
        };

        assert_eq!(q.min_after(), u64::MAX);
        assert_eq!(q.push(a), 10);
        assert_eq!(q.push(b), 10);
        // Out-of-order push is clamped to back.after (12) so VecDeque stays strictly monotonic.
        assert_eq!(q.push(out_of_order), 10);
        assert_eq!(q.len(), 3);

        // Before `a.after`: nothing ready.
        assert!(q.take_ready(9).is_empty());
        assert_eq!(q.len(), 3);
        assert_eq!(q.min_after(), 10);

        // At `finished == 10`: only `a` drains in O(ready); `b` and `out_of_order` remain.
        assert_eq!(q.take_ready(10), vec![a]);
        assert_eq!(q.len(), 2);
        assert_eq!(q.min_after(), 12);

        // At `finished == 12`: remaining monotonic items drain together.
        assert_eq!(
            q.take_ready(12),
            vec![b, DeferredClear { after: 12, ..out_of_order }]
        );
        assert_eq!(q.len(), 0);
        assert_eq!(q.min_after(), u64::MAX);
    }

    #[test]
    fn texflicker_sync_kin_safe_allows_compatible_and_rejects_unsafe() {
        let view = |mut resource: [u32; 14], format: u32, dim: u32, swizzle: u32, address: u64| {
            resource[0] = 3; // Texture2D
            let mut desc = [0u32; 16];
            desc[0] = format;
            desc[1] = dim;
            desc[2] = swizzle;
            desc[10] = address as u32;
            desc[11] = (address >> 32) as u32;
            View::Placed(false, resource, desc)
        };
        let mut tex = [0u32; 14];
        tex[4] = 512;
        tex[6] = 512;
        tex[8] = 98; // BC7_UNORM
        let mut twice = tex;
        twice[4] = 1024;
        twice[6] = 1024;
        let mut rect = tex;
        rect[4] = 512;
        rect[6] = 256;

        let swz = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        let old = view(tex, 98, 4, swz, 0x1000_0000);
        // Same / Moved / Sized preserved.
        assert_eq!(kin_safe(&old, &view(tex, 98, 4, swz, 0x1000_0000)), Kin::Same);
        assert_eq!(kin_safe(&old, &view(tex, 98, 4, swz, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin_safe(&old, &view(twice, 98, 4, swz, 0x2000_0000)), Kin::Sized);
        // Compatible format family (BC7_UNORM 98 <-> BC7_UNORM_SRGB 99), same swizzle, non-target -> Other.
        assert_eq!(kin_safe(&old, &view(rect, 99, 4, swz, 0x2000_0000)), Kin::Other);
        assert!(kin_safe(&old, &view(rect, 99, 4, swz, 0x2000_0000)).kept(2));
        assert!(!kin_safe(&old, &view(rect, 99, 4, swz, 0x2000_0000)).kept(1));
        // Incompatible format family (BC5 83 vs BC7 98) -> None (rejected).
        assert_eq!(kin_safe(&old, &view(rect, 83, 4, swz, 0x2000_0000)), Kin::None);
        // Different component mapping -> None (rejected for Moved, Sized, and Other).
        assert_eq!(kin_safe(&old, &view(rect, 98, 4, swz ^ 0x8, 0x2000_0000)), Kin::None);
        assert_eq!(kin_safe(&old, &view(tex, 98, 4, swz ^ 0x8, 0x2000_0000)), Kin::None);
        assert_eq!(kin_safe(&old, &view(twice, 98, 4, swz ^ 0x8, 0x2000_0000)), Kin::None);
        // Render target or depth-stencil target -> None (rejected for Moved, Sized, and Other).
        let mut rt = rect;
        rt[12] = 0x1;
        assert_eq!(kin_safe(&old, &view(rt, 98, 4, swz, 0x2000_0000)), Kin::None);
        let mut dsv = rect;
        dsv[12] = 0x2;
        assert_eq!(kin_safe(&old, &view(dsv, 98, 4, swz, 0x2000_0000)), Kin::None);
        let mut rt_same = tex;
        rt_same[12] = 0x1;
        assert_eq!(kin_safe(&view(rt_same, 98, 4, swz, 0x1000_0000), &view(rt_same, 98, 4, swz, 0x2000_0000)), Kin::None);
        // F01: UNORM/FLOAT vs UINT/SINT in the SAME typeless family MUST be rejected!
        let mut rgba = tex;
        rgba[8] = 28; // R8G8B8A8_UNORM
        assert_eq!(
            kin_safe(&view(rgba, 28, 4, swz, 0x1000_0000), &view(rgba, 30, 4, swz, 0x2000_0000)),
            Kin::None,
            "R8G8B8A8_UNORM vs R8G8B8A8_UINT must be rejected"
        );
        let mut r32 = tex;
        r32[8] = 41; // R32_FLOAT
        assert_eq!(
            kin_safe(&view(r32, 41, 4, swz, 0x1000_0000), &view(r32, 42, 4, swz, 0x2000_0000)),
            Kin::None,
            "R32_FLOAT vs R32_UINT must be rejected"
        );
        assert_eq!(
            kin_safe(&view(r32, 42, 4, swz, 0x1000_0000), &view(r32, 43, 4, swz, 0x2000_0000)),
            Kin::None,
            "R32_UINT vs R32_SINT must be rejected"
        );
        assert_eq!(
            kin_safe(&view(r32, 46, 4, swz, 0x1000_0000), &view(r32, 47, 4, swz, 0x2000_0000)),
            Kin::None,
            "R24_UNORM_X8_TYPELESS vs X24_TYPELESS_G8_UINT must be rejected"
        );
        // F01: DXGI_FORMAT_UNKNOWN (desc[0] == 0) resolves via resource[8], and 0 vs 0 rejects!
        let mut r32_uint = rect;
        r32_uint[8] = 42; // R32_UINT
        assert_eq!(
            kin_safe(&view(tex, 0, 4, swz, 0x1000_0000), &view(r32_uint, 0, 4, swz, 0x2000_0000)),
            Kin::None,
            "desc[0]==0 must resolve resource[8] (BC7_UNORM vs R32_UINT)"
        );
        let mut unk = tex;
        unk[8] = 0;
        assert_eq!(
            kin_safe(&view(unk, 0, 4, swz, 0x1000_0000), &view(unk, 0, 4, swz, 0x2000_0000)),
            Kin::None,
            "DXGI_FORMAT_UNKNOWN (0) vs DXGI_FORMAT_UNKNOWN (0) must be rejected"
        );
        // Different dimension (Cube vs 2D) -> None (rejected).
        assert_eq!(kin_safe(&old, &view(tex, 98, 9, swz, 0x2000_0000)), Kin::None);
        // Buffer view -> None (rejected).
        let mut buf = tex;
        buf[0] = 1;
        assert_eq!(kin_safe(&old, &View::Placed(false, buf, [98, 1, swz, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])), Kin::None);

        // F03: from_base shifts both Texture2D and Texture2DArray consistently.
        let mut arr_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: swz,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 1,
                    MipLevels: 6,
                    FirstArraySlice: 0,
                    ArraySize: 4,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 3.0,
                },
            },
        };
        from_base(&mut arr_srv, 2);
        // SAFETY: Texture2DArray variant.
        let t2a = unsafe { arr_srv.Anonymous.Texture2DArray };
        assert_eq!(t2a.MostDetailedMip, 0);
        assert_eq!(t2a.MipLevels, 5);
        assert_eq!(t2a.ResourceMinLODClamp, 1.0);
    }

    #[test]
    fn texflicker_sync_integer_formats_and_neutral_alpha() {
        for fmt in [3, 4, 7, 8, 12, 14, 17, 18, 22, 25, 30, 32, 36, 38, 42, 43, 47, 50, 52, 57, 59, 62, 64] {
            assert!(integer_format(fmt), "expected integer format {fmt}");
        }
        for fmt in [2, 10, 26, 28, 29, 31, 41, 46, 61, 71, 83, 95, 98, 99] {
            assert!(!integer_format(fmt), "expected non-integer format {fmt}");
        }
        assert_eq!(parse_neutral_alpha(None), 128);
        assert_eq!(parse_neutral_alpha(Some("127")), 127);
        assert_eq!(parse_neutral_alpha(Some(" 0 ")), 0);
        assert_eq!(parse_neutral_alpha(Some("255")), 255);
        assert_eq!(parse_neutral_alpha(Some("256")), 128);
        assert_eq!(parse_neutral_alpha(Some("nope")), 128);
    }
}

#[cfg(test)]
mod desc_slot_fast_tests {
    use super::*;
    use std::sync::{Arc, Barrier, RwLock};

    #[test]
    fn desc_slot_fast_unset_default_is_off() {
        if std::env::var_os("VICTORY_DESC_SLOT_FAST").is_none() {
            assert!(!super::super::desc_slot_fast(), "VICTORY_DESC_SLOT_FAST must default to OFF when unset");
            if std::env::var_os("VICTORY_TABLED_REREAD").is_none() {
                assert!(!tabled_reread(), "tabled_reread must stay OFF when unset");
            }
        }
    }

    #[test]
    fn desc_slot_fast_unchanged_and_lockfree_slot_checks() {
        // 1. Slots::contains & Slots::set_bit exact parity across word boundaries.
        let slots = Slots::new(4096);
        let probes = [0u32, 1, 63, 64, 65, 127, 128, 2047, 4095];
        for &idx in &probes {
            assert!(!slots.contains(idx));
            slots.set_bit(idx, true);
            assert!(slots.contains(idx));
            slots.set_bit(idx, false);
            assert!(!slots.contains(idx));
        }
        assert!(!slots.contains(4096), "out-of-bounds must be false");

        // 2. QueueMarks monotonic (seq << 1) | present state machine.
        let marks = Arc::new(QueueMarks::new(512));
        assert_eq!(marks.fast_queued(10), Some(false));
        assert_eq!(marks.fast_write(10), Some(0));
        assert!(marks.cas_max_state(10, 5, true));
        assert_eq!(marks.fast_queued(10), Some(true));
        assert_eq!(marks.fast_write(10), Some(5));
        // Older seq must be rejected.
        assert!(!marks.cas_max_state(10, 4, false));
        assert!(!marks.cas_max_state(10, 5, false));
        assert_eq!(marks.fast_write(10), Some(5));
        // Newer seq write overwrites.
        assert!(marks.cas_max_state(10, 7, true));
        assert_eq!(marks.fast_write(10), Some(7));
        // clear_if_write for stale write=5 must FAIL and preserve write=7!
        assert!(!marks.clear_if_write(10, 5));
        assert_eq!(marks.fast_queued(10), Some(true));
        assert_eq!(marks.fast_write(10), Some(7));
        // clear_if_write for current write=7 succeeds.
        assert!(marks.clear_if_write(10, 7));
        assert_eq!(marks.fast_queued(10), Some(false));
        assert_eq!(marks.fast_write(10), Some(0));

        // 3. Unchanged-slot recheck & take_out_keep_newer equivalence under QueueIngress.
        let ingress = QueueIngress::new();
        let mut q = TextureQueue::with_marks(marks.clone());
        assert!(ingress.push_write(&marks, 42, 10, 10, false));
        q.apply_ingress(&ingress);
        let w1 = marks.fast_write(42).expect("write");
        assert!(w1 > 0);
        // Simulate unchanged-slot recheck -> re-arms for frame + 4.
        q.recheck(42, w1, 14, (0x1000, 4096), 0xabcd_ef01, 0, 10);
        assert_eq!(marks.checked_count(), 1);
        assert_eq!(q.checked_if_same(42, w1), Some((0x1000, 4096, 0xabcd_ef01, 0, 10)));
        // Concurrent newer write arrives BEFORE Told::Done(None) of w1!
        assert!(ingress.push_write(&marks, 42, 15, 15, false));
        let w2 = marks.fast_write(42).expect("newer write");
        assert!(w2 > w1);
        // Told::Done(w1) must NOT remove w2 from marks OR after ingress drain!
        assert!(q.take_out_keep_newer(42, w1));
        assert_eq!(marks.fast_queued(42), Some(true), "marks must keep concurrent newer write w2");
        assert_eq!(marks.fast_write(42), Some(w2));
        q.apply_ingress(&ingress);
        assert_eq!(q.entry(42).map(|e| e.write), Some(w2), "queue must retain newer write w2 after drain");
    }

    #[test]
    fn desc_slot_fast_placed_invalidation_and_park_wake() {
        // 1. Spans::slots_in_into and slots_holding_into exact parity + stale invalidation
        //    under both Rule::Start (default) and Rule::Overlap.
        let mut spans = Spans::default();
        let stale0 = spans.note(1, 0x10_0000, 0x20_0000, true);
        spans.shows(1, 0, 0x18_0000);
        assert!(stale0.is_empty());
        // Rule::Start: same start with different end invalidates slot 1.
        let stale1 = spans.note(2, 0x10_0000, 0x30_0000, true);
        spans.shows(2, 0, 0x28_0000);
        assert_eq!(stale1, vec![1], "Rule::Start replacement must invalidate slot 1");
        // Rule::Overlap: mid-span overlap invalidates slot 2.
        spans.rule = Rule::Overlap;
        let stale2 = spans.note(4, 0x18_0000, 0x34_0000, true);
        spans.shows(4, 0, 0x2c_0000);
        assert_eq!(stale2, vec![2], "Rule::Overlap must invalidate slot 2");
        let _ = spans.note(3, 0x40_0000, 0x50_0000, true);
        spans.shows(3, 0, 0x44_0000);

        let mut got_in = Vec::new();
        spans.slots_in_into(0x14_0000, 0x45_0000, &mut got_in);
        got_in.sort_unstable();
        let mut ref_in = spans.slots_in(0x14_0000, 0x45_0000);
        ref_in.sort_unstable();
        assert_eq!(got_in, ref_in);

        let mut got_hold = Vec::new();
        spans.slots_holding_into(0x43_0000, 0x48_0000, &mut got_hold);
        got_hold.sort_unstable();
        let mut ref_hold = spans.slots_holding(0x43_0000, 0x48_0000);
        ref_hold.sort_unstable();
        assert_eq!(got_hold, ref_hold);
        assert_eq!(got_hold, vec![3]);

        // 2. ParkAway active/dormant transition, checked/mapped count accounting, and remap wake.
        let marks = Arc::new(QueueMarks::new(1024));
        let ingress = QueueIngress::new();
        let mut q = TextureQueue::with_marks(marks.clone());
        assert!(ingress.push_write(&marks, 10, 1, 1, false));
        assert!(ingress.push_write(&marks, 20, 1, 1, false));
        q.apply_ingress(&ingress);
        let w10 = q.entry(10).unwrap().write;
        let w20 = q.entry(20).unwrap().write;

        // Put slot 10 into checked + slot 20 into mapped, then park both immediately.
        q.recheck(10, w10, 5, (0x1000, 4096), 0x9999, 0, 1);
        q.partly(20, w20, 2, 4096);
        assert_eq!(marks.checked_count(), 1);
        assert_eq!(marks.mapped_count(), 1);
        q.park_away_or_later(10, w10, 5, 64, true);
        q.park_away_or_later(20, w20, 5, 64, true);
        assert_eq!(marks.checked_count(), 0, "park_away_or_later must update checked_count");
        assert_eq!(marks.mapped_count(), 0, "park_away_or_later must update mapped_count");
        assert!(q.is_dormant(10) && q.is_dormant(20));
        assert_eq!(q.active_len, 0);

        // Scan with skip=true must skip all dormant slots cleanly.
        let mut due_fast = Due::default();
        let census = q.collect_due_and_census_mode(100, &mut due_fast, true, false);
        assert_eq!(census[0], 2);
        assert_eq!(census[1], 0, "dormant parked slots must not be due");

        // Remap wakes slot 10 via changed_soon_with_seq -> immediately active again!
        q.changed_soon_with_seq(10, 100, 101, ingress.alloc_seq());
        assert!(!q.is_dormant(10));
        assert!(q.is_dormant(20));
        assert_eq!(q.active_len, 1);

        // Due::ordered_reusing_into exact parity with Due::ordered_with (both default & prioritized).
        for prioritized in [false, true] {
            let mut d1 = Due::default();
            let mut d2 = Due::default();
            q.collect_due_and_census_mode(105, &mut d1, true, prioritized);
            q.collect_due_and_census_mode(105, &mut d2, true, prioritized);
            let (o_ref, k_ref) = d1.ordered_with(64, prioritized);
            let mut o_fast = Vec::new();
            let mut k_fast = Vec::new();
            d2.ordered_reusing_into(64, prioritized, &mut o_fast, &mut k_fast);
            assert_eq!(o_ref, o_fast);
            assert_eq!(k_ref, k_fast);
            assert_eq!(o_fast.len(), 1);
            assert_eq!(o_fast[0].0, 10);
        }

        // Overflow wake wakes remaining dormant slot 20.
        assert_eq!(q.wake_all_away(110), 1);
        assert!(!q.is_dormant(20));
        assert_eq!(q.active_len, 2);
    }

    #[test]
    fn desc_slot_fast_queue_ingress_mt_stress_and_bench() {
        const SLOTS: usize = 4096;
        const PRODUCERS: usize = 8;
        const OPS_PER_PRODUCER: usize = 20_000;

        // 1. Multi-threaded correctness stress: 8 concurrent WRITE/TABLE/STALE producers
        //    + 1 consumer continuously draining DUE + TELL::Done (take_out_keep_newer).
        let marks2 = Arc::new(QueueMarks::new(SLOTS));
        let ingress2 = Arc::new(QueueIngress::new());
        let queue2 = Arc::new(RwLock::new(TextureQueue::with_marks(marks2.clone())));
        let producers_left = Arc::new(std::sync::atomic::AtomicUsize::new(PRODUCERS));
        let bar2 = Arc::new(Barrier::new(PRODUCERS + 1));
        std::thread::scope(|s| {
            for p in 0..PRODUCERS {
                let marks = marks2.clone();
                let ingress = ingress2.clone();
                let left = producers_left.clone();
                let bar = bar2.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut rng = 0x2000_0003u64 ^ ((p as u64 + 1) * 0xbf58_476d_1ce4_e5b9);
                    for i in 0..OPS_PER_PRODUCER {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let slot = (rng as u32) % (SLOTS as u32);
                        let frame = (i as u64) / 200;
                        match rng % 10 {
                            0..=6 => {
                                let due = if rng % 4 == 0 { frame + 8 } else { frame };
                                ingress.push_write(&marks, slot, frame, due, false);
                            }
                            7 => {
                                ingress.push_write(&marks, slot, frame, frame, true);
                            }
                            8 => {
                                ingress.push_remove(&marks, slot, true, false);
                            }
                            _ => {
                                ingress.push_remove(&marks, slot, false, false);
                            }
                        }
                    }
                    left.fetch_sub(1, Ordering::Release);
                });
            }
            {
                let ingress = ingress2.clone();
                let queue = queue2.clone();
                let left = producers_left.clone();
                let bar = bar2.clone();
                s.spawn(move || {
                    let mut due = Due::default();
                    let mut order = Vec::new();
                    let mut known = Vec::new();
                    bar.wait();
                    while left.load(Ordering::Acquire) > 0 {
                        {
                            let mut q = queue.write().unwrap();
                            q.apply_ingress(&ingress);
                            due.clear_bounded();
                            let _ = q.collect_due_and_census_mode(10_000, &mut due, true, false);
                        }
                        due.ordered_reusing_into(128, false, &mut order, &mut known);
                        if !order.is_empty() {
                            let mut q = queue.write().unwrap();
                            q.apply_ingress(&ingress);
                            for &(slot, write) in &order {
                                let _ = q.take_out_keep_newer(slot, write);
                            }
                        }
                    }
                });
            }
        });
        // Final drain & full invariant audit: marks and TextureQueue MUST agree on every single slot!
        {
            let mut q = queue2.write().unwrap();
            q.apply_ingress(&ingress2);
            assert_eq!(q.entries.len(), q.by_slot.len());
            assert_eq!(marks2.len(), q.entries.len());
            assert_eq!(marks2.checked_count(), q.checked.len());
            assert_eq!(marks2.mapped_count(), q.mapped.len());
            let mut counts = [0u64; 3];
            for (pos, e) in q.entries.iter().enumerate() {
                assert_eq!(q.by_slot.get(&e.index).copied(), Some(pos as u32));
                if let Some(k) = TextureQueue::entry_census_kind(e) {
                    counts[k] += 1;
                }
            }
            assert_eq!(q.counts, counts);
            for slot in 0..SLOTS as u32 {
                let expected = q.entry(slot).map_or(0, |e| e.write);
                assert_eq!(
                    marks2.fast_write(slot),
                    Some(expected),
                    "slot {slot}: QueueMarks diverged from TextureQueue after concurrent stress"
                );
                assert_eq!(marks2.fast_queued(slot), Some(expected != 0));
            }
        }

        // 2. Release microbenchmark: 8 producers + 1 pass thread (160,000 WRITE/TABLE ops + DUE/TELL passes)
        //    comparing legacy global RwLock<TextureQueue> vs 64-shard QueueIngress.
        // Baseline: single global RwLock<TextureQueue>.
        let base_marks = Arc::new(QueueMarks::new(SLOTS));
        let base_q = Arc::new(RwLock::new(TextureQueue::with_marks(base_marks)));
        let base_left = Arc::new(std::sync::atomic::AtomicUsize::new(PRODUCERS));
        let bar_base = Arc::new(Barrier::new(PRODUCERS + 1));
        let t_base = std::time::Instant::now();
        std::thread::scope(|s| {
            for p in 0..PRODUCERS {
                let q = base_q.clone();
                let left = base_left.clone();
                let bar = bar_base.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut rng = 0x3000_0007u64 ^ ((p as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
                    for i in 0..OPS_PER_PRODUCER {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let slot = (rng as u32) % (SLOTS as u32);
                        let frame = (i as u64) / 200;
                        let mut g = q.write().unwrap();
                        if rng % 10 < 8 {
                            g.written(slot, frame, frame, false);
                        } else {
                            let _ = g.take_out(slot);
                        }
                    }
                    left.fetch_sub(1, Ordering::Release);
                });
            }
            {
                let q = base_q.clone();
                let left = base_left.clone();
                let bar = bar_base.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut passes = 0u64;
                    while left.load(Ordering::Acquire) > 0 {
                        let mut due = Due::default();
                        {
                            let g = q.write().unwrap();
                            let _ = g.collect_due_and_census_mode(10_000, &mut due, false, false);
                        }
                        let (order, _) = due.ordered_with(64, false);
                        if !order.is_empty() {
                            let mut g = q.write().unwrap();
                            for (slot, write) in order {
                                g.done(slot, write);
                            }
                        }
                        passes += 1;
                    }
                    std::hint::black_box(passes);
                });
            }
        });
        let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;

        // Fast: 64-shard QueueIngress + QueueMarks CAS-max + batched drain on DUE/TELL.
        let fast_marks = Arc::new(QueueMarks::new(SLOTS));
        let fast_ingress = Arc::new(QueueIngress::new());
        let fast_q = Arc::new(RwLock::new(TextureQueue::with_marks(fast_marks.clone())));
        let fast_left = Arc::new(std::sync::atomic::AtomicUsize::new(PRODUCERS));
        let bar_fast = Arc::new(Barrier::new(PRODUCERS + 1));
        let t_fast = std::time::Instant::now();
        std::thread::scope(|s| {
            for p in 0..PRODUCERS {
                let marks = fast_marks.clone();
                let ingress = fast_ingress.clone();
                let left = fast_left.clone();
                let bar = bar_fast.clone();
                s.spawn(move || {
                    bar.wait();
                    let mut rng = 0x3000_0007u64 ^ ((p as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
                    for i in 0..OPS_PER_PRODUCER {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let slot = (rng as u32) % (SLOTS as u32);
                        let frame = (i as u64) / 200;
                        if rng % 10 < 8 {
                            ingress.push_write(&marks, slot, frame, frame, false);
                        } else {
                            ingress.push_remove(&marks, slot, true, false);
                        }
                    }
                    left.fetch_sub(1, Ordering::Release);
                });
            }
            {
                let ingress = fast_ingress.clone();
                let q = fast_q.clone();
                let left = fast_left.clone();
                let bar = bar_fast.clone();
                s.spawn(move || {
                    let mut due = Due::default();
                    let mut order = Vec::new();
                    let mut known = Vec::new();
                    bar.wait();
                    let mut passes = 0u64;
                    while left.load(Ordering::Acquire) > 0 {
                        {
                            let mut g = q.write().unwrap();
                            g.apply_ingress(&ingress);
                            due.clear_bounded();
                            let _ = g.collect_due_and_census_mode(10_000, &mut due, true, false);
                        }
                        due.ordered_reusing_into(256, false, &mut order, &mut known);
                        if !order.is_empty() {
                            let mut g = q.write().unwrap();
                            g.apply_ingress(&ingress);
                            for &(slot, write) in &order {
                                let _ = g.take_out_keep_newer(slot, write);
                            }
                        }
                        passes += 1;
                    }
                    let mut g = q.write().unwrap();
                    g.apply_ingress(&ingress);
                    std::hint::black_box(passes);
                });
            }
        });
        let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BENCH[queue_ingress_8p1c]: base_global_rwlock={base_ms:.2}ms | fast_64shard_ingress={fast_ms:.2}ms | speedup={:.2}x",
            base_ms / fast_ms.max(0.001)
        );
    }
}
