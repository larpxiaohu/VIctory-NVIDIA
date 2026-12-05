//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// 人脸重定位计算 CS_DefragHeap_ComputeRelocations 的调度统计。
/// Direct dispatches of CS_DefragHeap_ComputeRelocations, the groups they named,
/// and indirect dispatches whose group count is not known here.
static DEFRAG_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DEFRAG_GROUPS: AtomicU64 = AtomicU64::new(0);
static DEFRAG_INDIRECT: AtomicU64 = AtomicU64::new(0);

const DEFRAG_HASH: &str = "02384a60fda6f2d0";

pub(crate) fn defrag_counts() -> (u64, u64, u64) {
    (
        DEFRAG_DISPATCHES.load(Ordering::Relaxed),
        DEFRAG_GROUPS.load(Ordering::Relaxed),
        DEFRAG_INDIRECT.load(Ordering::Relaxed),
    )
}

pub(crate) static MESHLET_DISPATCH_CALLS: AtomicU64 = AtomicU64::new(0);

fn note_dispatch(p: &HostPipeline) {
    DISPATCHED.fetch_add(1, Ordering::Relaxed);
    if p.stages.first().is_some_and(|s| s.shader.hash == "6b82bc7d22016cb5") {
        MESHLET_DISPATCH_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

fn note_defrag(p: &HostPipeline, groups: Option<u64>) {
    let Some(stage) = p.stages.first() else {
        return;
    };
    if stage.shader.hash != DEFRAG_HASH {
        return;
    }
    if let Some(groups) = groups {
        DEFRAG_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        DEFRAG_GROUPS.fetch_add(groups, Ordering::Relaxed);
    } else {
        DEFRAG_INDIRECT.fetch_add(1, Ordering::Relaxed);
    }
}

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    #[inline]
    pub(crate) fn has_uav(&self) -> bool {
        self.groups.iter().any(|g| g.has_uav)
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Write marks: while a stage's tables are walked, whether its
    /// pipeline's marks cover every store (`HostPipeline::marks_complete`):
    /// its declarations of copies with marks are marked ([`readable`]).
    static MARKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// Entries of tables not made afresh that the list of this epoch
    /// ([`HostList::epoch`]) brought up to date, and whether that read the
    /// tested depth target ([`table_same`]).
    static SAME_ENTRIES: std::cell::RefCell<(u64, Vec<(SameEntry, bool)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
    /// O(1) 2-way 512-slot epoch-tagged cache replacing linear scan of
    /// `SAME_ENTRIES` under `VICTORY_LIST_FAST_V2=1`.
    static SAME_ENTRIES_V2: std::cell::RefCell<Option<SameEntryCache>> =
        const { std::cell::RefCell::new(None) };
}

/// A table entry as [`SAME_ENTRIES`] knows it: its handle, the heap, read as
/// what, the record, the depth target the draw only tests, and the active
/// `VICTORY_ALIAS_CAST` generation (0 when off).
type SameEntry = (u64, usize, ResourceType, [u64; 4], usize, u64);

const SAME_CACHE_SLOTS: usize = 512;
const SAME_CACHE_MASK: usize = SAME_CACHE_SLOTS - 1;

#[inline]
fn same_entry_hash(key: &SameEntry) -> usize {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let kind = match key.2 {
        ResourceType::Cbv => 1u64,
        ResourceType::Srv => 2u64,
        ResourceType::Uav => 3u64,
        ResourceType::Sampler => 4u64,
        ResourceType::Other(v) => 16u64 + u64::from(v),
    };
    let mut h = key.0.wrapping_mul(K);
    h ^= (key.1 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= kind.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= key.3[0] ^ key.3[1].rotate_left(17) ^ key.3[2].rotate_left(33) ^ key.3[3].rotate_left(49);
    h ^= (key.4 as u64).rotate_left(23);
    h ^= key.5.wrapping_mul(0x517C_C1B7_2722_0A95);
    (((h ^ (h >> 30)).wrapping_mul(K) >> 55) as usize) & (SAME_CACHE_MASK & !1)
}

struct SameEntryCache {
    epochs: Box<[u64; SAME_CACHE_SLOTS]>,
    entries: Box<[(SameEntry, bool); SAME_CACHE_SLOTS]>,
}

impl SameEntryCache {
    fn new() -> Self {
        let empty: SameEntry = (0, 0, ResourceType::Srv, [0; 4], 0, 0);
        Self {
            epochs: vec![0u64; SAME_CACHE_SLOTS].into_boxed_slice().try_into().unwrap(),
            entries: vec![(empty, false); SAME_CACHE_SLOTS].into_boxed_slice().try_into().unwrap(),
        }
    }

    #[inline]
    fn lookup(&self, epoch: u64, key: &SameEntry) -> Option<bool> {
        if epoch == 0 {
            return None;
        }
        let base = same_entry_hash(key);
        if self.epochs[base] == epoch && &self.entries[base].0 == key {
            return Some(self.entries[base].1);
        }
        if self.epochs[base + 1] == epoch && &self.entries[base + 1].0 == key {
            return Some(self.entries[base + 1].1);
        }
        None
    }

    #[inline]
    fn store(&mut self, epoch: u64, key: SameEntry, depth: bool) {
        if epoch == 0 {
            return;
        }
        let base = same_entry_hash(&key);
        let idx = if self.epochs[base] != epoch || self.entries[base].0 == key {
            base
        } else {
            base + 1
        };
        self.epochs[idx] = epoch;
        self.entries[idx] = (key, depth);
    }
}

fn same_entry_lookup(epoch: u64, key: &SameEntry) -> Option<bool> {
    if crate::shadow::list_fast_v2() {
        return SAME_ENTRIES_V2.with_borrow(|c| c.as_ref().and_then(|cache| cache.lookup(epoch, key)));
    }
    SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
        if *at != epoch {
            *at = epoch;
            seen.clear();
        }
        seen.iter().find(|(k, _)| k == key).map(|&(_, depth)| depth)
    })
}

fn same_entry_store(epoch: u64, key: SameEntry, depth: bool) {
    if crate::shadow::list_fast_v2() {
        SAME_ENTRIES_V2.with_borrow_mut(|c| {
            c.get_or_insert_with(SameEntryCache::new).store(epoch, key, depth);
        });
        return;
    }
    SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
        if *at != epoch {
            *at = epoch;
            seen.clear();
        }
        if seen.len() < 256 {
            seen.push((key, depth));
        }
    });
}

/// Whether [`State::bring_bake_sources`] synchronously uploads the exact
/// textures referenced by a decoration bake draw (`VICTORY_BAKE_SOURCES=0`: off).
fn bake_sources_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SOURCES").is_none_or(|v| v != "0"))
}

/// Resolves the synchronous full-heap texture pass budget before decoration
/// bakes: when `VICTORY_BAKE_SOURCES` is enabled (the default) and
/// `VICTORY_BAKE_TEXTURES_MS` is not explicitly set, return `0` so decoration
/// bakes upload only their own referenced sources instead of stalling for up
/// to 1,500 ms uploading thousands of unrelated world textures synchronously.
fn resolve_bake_ms(explicit: Option<u64>, sources_on: bool) -> u64 {
    match explicit {
        Some(ms) => ms,
        None if sources_on => 0,
        None => 1500,
    }
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds the full-heap pass may take just before a draw of the title's
/// decoration bake (`VICTORY_BAKE_TEXTURES_MS`, default 0 when
/// `VICTORY_BAKE_SOURCES=1`, else 1500).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let parse = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            parse("VICTORY_EARLY_TEXTURES_MS").unwrap_or(12),
            resolve_bake_ms(parse("VICTORY_BAKE_TEXTURES_MS"), bake_sources_on()),
        )
    })
}

pub(crate) static BAKE_GATED_READS: AtomicU64 = AtomicU64::new(0);
pub(crate) static BAKE_GATE_US: AtomicU64 = AtomicU64::new(0);

fn bake_settle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SETTLE").is_some_and(|v| v == "1"))
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The counts [`State::bring_bake_sources`] keeps, since the start: bake
/// draws; sources found; of them, already what title memory holds; slots
/// that showed another view; textures without a host copy yet; host
/// written textures published; sources whose memory is not mapped; host
/// copies that held other bytes; uploads that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (VICTORY_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `VICTORY_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Whether `shader` is a program of the title's decoration bake.
fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    let h = shader.hash.as_str();
    BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
}

pub(crate) fn is_bake_shader(shader: &crate::pipeline::Shader) -> bool {
    bake_shader(shader)
}

/// Whether a draw with the title pipeline `pipeline` bound gets the pass of
/// its own ahead of a bake ([`State::early_textures`]) by its programs:
/// written-down lists (`crate::list::thin`) translate such draws at the
/// title's call. The bakes [`State::is_bake_draw`] finds by their targets
/// alone are not known at the bind.
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    early_budgets().1 > 0 && crate::pipeline::shaders_any(pipeline, bake_shader)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Records a speculative clamp can read from both the named resource and its shadow.
fn indirect_window_records(step: u64, shadow_left: u64, resource_left: u64, wanted: u32) -> u32 {
    (shadow_left.min(resource_left) / step)
        .min(WINDOW_MOST)
        .min(u64::from(wanted)) as u32
}

#[test]
fn indirect_window_records_respect_the_named_resource_end() {
    assert_eq!(indirect_window_records(32, 512, 64, 16), 2);
    assert_eq!(indirect_window_records(32, 512, 63, 16), 1);
    assert_eq!(indirect_window_records(32, 512, 20, 16), 0);
    assert_eq!(indirect_window_records(32, 96, 512, 16), 3);
    assert_eq!(indirect_window_records(32, 512, 512, 4), 4);
    assert_eq!(indirect_window_records(32, 8192, 8192, 128), 64);
}

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 1,
    })
}

/// Whether an open `VICTORY_INDIRECT_BATCH>=2` batch ends before an indirect
/// execution whose argument range shaders were declared to write since the
/// batch opened (`VICTORY_INDIRECT_BATCH_BREAK=1`; OFF by default;
/// ported from Darner 4938c39 by kisekinopureya).
///
/// The title's meshlet culling runs `CS_BatchCullMeshlets`,
/// `CS_BatchCullPreSkinnedMeshlets_Prev`, and `CS_BatchCullInitArgs` as
/// indirect dispatches over one argument buffer with no barrier between them;
/// clamped in one batch, the last read stale arguments before the first two
/// had written them. Left OFF by default after rc1 (with this ON) hit a GPU
/// TDR (LiveKernelEvent 141) on BOAT gameplay entry; opt in with `=1`.
fn parse_batch_break(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| v == "1")
}

fn batch_break() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_batch_break(std::env::var("VICTORY_INDIRECT_BATCH_BREAK").ok().as_deref()))
}

/// Range-aware batched clamps (upstream 70fddbac, no timing reported).
/// Off by default. With the launcher's mode 2, KEEP can change at each
/// indirect execution during an in-run A/B. Mode 3 opts in unconditionally.
fn keep_batches() -> bool {
    match batches() {
        2 => crate::asked_for!("VICTORY_INDIRECT_KEEP"),
        3 => true,
        _ => false,
    }
}

static BATCH_RECORDED: AtomicU64 = AtomicU64::new(0);
static BATCH_KEPT: AtomicU64 = AtomicU64::new(0);

fn measuring_batches(keep: bool) -> bool {
    #[cfg(any(feature = "ab", feature = "diagnostics"))]
    if !keep && batches() == 2 {
        static AB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return *AB.get_or_init(|| crate::ab::bit("VICTORY_INDIRECT_KEEP").is_some());
    }
    keep
}

pub(crate) fn batch_counts(frames: f64) -> Option<(f64, f64)> {
    if !measuring_batches(keep_batches()) {
        return None;
    }
    let take = |n: &AtomicU64| n.swap(0, Ordering::Relaxed) as f64 / frames;
    Some((take(&BATCH_RECORDED), take(&BATCH_KEPT)))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
    keep: Option<Box<KeptBatch>>,
}

struct KeptBatch {
    writes: crate::indirect::batch::WriteLog,
    epoch: u64,
    /// Mode 2 would record a fresh pass at the next use. Preserve its
    /// global UAV ordering even if only its scratch computation is saved.
    wait: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// Fixed-capacity zero-allocation cache of recent argument copies for
/// `VICTORY_INDIRECT_HEAP_FAST=1`.
static ARGUMENT_COPIES_FAST: std::sync::Mutex<[Option<std::sync::Weak<crate::shadow::Shadow>>; crate::indirect::batch::SOURCES]> =
    std::sync::Mutex::new([const { None }; crate::indirect::batch::SOURCES]);

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// Zero-allocation stack-returning version of [`argument_copies`]
/// (`VICTORY_INDIRECT_HEAP_FAST=1`): keeps up to `SOURCES` weak pointers inline
/// and skips downgrading/rotating when `first` is already at slot 0.
fn argument_copies_fast(
    first: &std::sync::Arc<crate::shadow::Shadow>,
) -> ([Option<(u64, ID3D12Resource)>; crate::indirect::batch::SOURCES - 1], usize) {
    let first_id = first.id();
    let mut out: [Option<(u64, ID3D12Resource)>; crate::indirect::batch::SOURCES - 1] = [const { None }; crate::indirect::batch::SOURCES - 1];
    let mut count = 0usize;
    let mut copies = ARGUMENT_COPIES_FAST.lock().unwrap_or_else(|e| e.into_inner());
    let already_front = copies[0]
        .as_ref()
        .and_then(std::sync::Weak::upgrade)
        .is_some_and(|s| s.id() == first_id);
    if already_front {
        for slot in &mut copies[1..] {
            if let Some(weak) = slot.as_ref() {
                if let Some(s) = weak.upgrade() {
                    if s.id() != first_id && count < out.len() {
                        out[count] = Some((s.id(), s.buffer.clone()));
                        count += 1;
                    }
                } else {
                    *slot = None;
                }
            }
        }
        return (out, count);
    }
    let mut next: [Option<std::sync::Weak<crate::shadow::Shadow>>; crate::indirect::batch::SOURCES] =
        [const { None }; crate::indirect::batch::SOURCES];
    next[0] = Some(std::sync::Arc::downgrade(first));
    let mut next_len = 1usize;
    for slot in copies.iter() {
        let Some(weak) = slot.as_ref() else {
            continue;
        };
        let Some(s) = weak.upgrade() else {
            continue;
        };
        let id = s.id();
        if id == first_id {
            continue;
        }
        if count < out.len() {
            out[count] = Some((id, s.buffer.clone()));
            count += 1;
        }
        if next_len < next.len() {
            next[next_len] = Some(weak.clone());
            next_len += 1;
        }
    }
    *copies = next;
    (out, count)
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// With `VICTORY_CARD_TIMES=1`: the kind of the draws into the bound
    /// targets ([`crate::host::card_times`]), set with them.
    card_target: crate::host::card_times::Kind,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Cached render-target and depth-stencil transition tracking (epoch-checked
    /// against `HostList::state_epoch` when `VICTORY_STATE_SYNC_FIX=1`).
    state_sync: crate::flicker_diag::StateSyncCache,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// `(host_list_ptr, recording_epoch)` of the active `batch` / `window`
    /// (`VICTORY_INDIRECT_HEAP_FAST=1`): replaces `list.first_use(BATCH_USE/WINDOW_USE)`
    /// without locking `HostList::deferred`.
    batch_list: (usize, u64),
    window_list: (usize, u64),
    /// Reusable [`crate::indirect::batch::FastTable`] kept across batches on
    /// this recording state so new batches need zero heap allocations.
    batch_table_spare: Option<Box<crate::indirect::batch::FastTable>>,
    /// Per-list indirect merge tracking when `!merge::on()` (`VICTORY_INDIRECT_HEAP_FAST=1`):
    /// avoids locking `HostList::indirect_run` twice per indirect execution while
    /// preserving exact `merge::line` telemetry counts.
    last_indirect: Option<((usize, u64), crate::indirect::merge::Run)>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// Per-list `(depth_resource, depth_size)` already gathered into
    /// `ambient`'s point grid since the last `Role::Radiance` or `State::reset`,
    /// deduplicating `place + gather` across `MISS_OPAQUE` and `MISS_ALPHA`
    /// when `VICTORY_REFLECT_MISS_SEED` or `VICTORY_AMBIENT_FAST=1` is on.
    ambient_gathered: Option<(usize, [u32; 2])>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// The host list (its address) and its recording epoch
    /// ([`HostList::recording_epoch`]) the host tracking above is valid for
    /// (`VICTORY_ROOT_ARG_SKIP=1`, ported from Darner `deee533a2` + `585394a`).
    host_list: (usize, u64),
    /// `VICTORY_ROOT_ARG_SKIP=1` / `VICTORY_STATE_DEDUP=1`: the graphics root
    /// arguments the host list holds since its root signature was last set
    /// ([`crate::root_args`]).
    root_args: crate::root_args::RootArgs,
    /// `VICTORY_STATE_DEDUP=1`: the compute root arguments the host list holds
    /// since its compute root signature was last set or clobbered by an internal
    /// compute pass.
    compute_root_args: crate::root_args::RootArgs,
    /// `VICTORY_STATE_DEDUP=1`: host-list dynamic IA/RS/OM state (topology, VB,
    /// IB, viewports, scissors, blend factor, stencil ref).
    host_dyn: crate::root_args::DynState,
    /// Tables made afresh in this list: (table, slot count, contents, uncast_conflict) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64, bool), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// `VICTORY_ALIAS_CAST=1`: last observed `resource::alias_cast_gen()` for
    /// `fresh_tables`; clears `fresh_tables` when any castable `R32_UINT`
    /// source is created or evicted so cached tables never retain stale views.
    fresh_tables_cast_gen: u64,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Cached dynamic UAV slots in the title's already-bound view heap for
    /// zero-WFI / zero-heap-switch `reflect_fast::clear_u31` / `clamp_u31`:
    /// `(title_heap_ptr, host_heap_id, tex_raw, format_i32, mip_slice, slot_index)`.
    clear_uav_slots: Vec<(usize, u64, usize, i32, u32, u32)>,
    /// Write marks: the views the stage being bound binds at its root UAVs
    /// (by the title's root parameter), found before its user data
    /// ([`State::resolve_root_bounds`]): what `USER_VIEW_MARK` answers.
    root_bounds: Vec<(u8, crate::write_marks::RootBound)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// See [`State::rebinds`].
    rebinds: [u64; 2],
    /// `VICTORY_PM4_FAST=1`: lazily allocated per-list dirty bitmasks, inline
    /// register banks, direct-indexed root arguments, and MRU caches. Strictly
    /// `None` when unset.
    fast: Option<Box<crate::pm4_fast::FastDrawState>>,
}

/// Bound view & sampler heaps resolved once per `State::bind` under `VICTORY_PM4_FAST=1`.
#[derive(Clone, Copy, Default)]
struct BoundHeaps {
    view: Option<&'static crate::descriptor::Heap>,
    view_host: Option<&'static crate::descriptor::host::HostHeap>,
    sampler: Option<&'static crate::descriptor::Heap>,
}

impl BoundHeaps {
    #[inline]
    fn resolve(heaps: [usize; 2]) -> Self {
        let mut out = Self::default();
        for h in heaps {
            if h == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(h as This);
            if heap.samplers() {
                if out.sampler.is_none() {
                    out.sampler = Some(heap);
                }
            } else if out.view.is_none() {
                out.view = Some(heap);
                out.view_host = heap.host();
            }
        }
        out
    }

    #[inline]
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        if let Some(h) = self.view && h.index(handle).is_some() {
            return Some(h);
        }
        if let Some(h) = self.sampler && h.index(handle).is_some() {
            return Some(h);
        }
        None
    }

    #[inline]
    fn mark_views(&self) -> Option<&'static crate::write_marks::MarkViews> {
        self.view_host?.mark_views()
    }
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n, true);
        }
    }
}

impl State {
    #[inline]
    fn fast_mut(&mut self) -> &mut crate::pm4_fast::FastDrawState {
        self.fast
            .get_or_insert_with(|| Box::new(crate::pm4_fast::FastDrawState::default()))
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self, retire_resources: bool) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n, retire_resources);
        }
        self.fresh_tables.clear();
        self.fresh_tables_cast_gen = 0;
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.clear_uav_slots.clear();
        if let Some(fast) = &mut self.fast {
            fast.clear_fresh_mru();
        }
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
struct HeapRanges<T> {
    /// Index into `dense` per slot (`u32::MAX` = empty).
    index: Vec<u32>,
    /// Tightly packed `(slot, (T, from, to))` for active slots only.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

/// One live buffer copy referenced by active slots in [`FastHeapRanges`].
struct FastCopySlot<T> {
    copy: Option<T>,
    key: usize,
    count: u32,
}

/// Copy-indexed dense storage for [`BufferSweep`] (`VICTORY_INDIRECT_HEAP_FAST=1`):
/// stores 24-byte `Copy` entries `(slot, copy_idx, from, to)` so `forget_part`/
/// `set` avoid per-slot `Arc` refcount churn and per-frame span aggregation is
/// a direct array-indexed sequential scan instead of a 72,000-probe `HashMap`.
struct FastHeapRanges<T> {
    index: Vec<u32>,
    dense: Vec<(u32, u32, u64, u64)>,
    copies: Vec<FastCopySlot<T>>,
    free_copies: Vec<u32>,
    key_to_idx: std::collections::HashMap<usize, u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl<T> Default for FastHeapRanges<T> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            dense: Vec::new(),
            copies: Vec::new(),
            free_copies: Vec::new(),
            key_to_idx: Default::default(),
        }
    }
}

impl<T: Clone> FastHeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
        self.copies.clear();
        self.free_copies.clear();
        self.key_to_idx.clear();
    }

    #[inline]
    fn release_copy(&mut self, copy_idx: u32) {
        let slot = &mut self.copies[copy_idx as usize];
        slot.count -= 1;
        if slot.count == 0 {
            let key = slot.key;
            slot.copy = None;
            self.key_to_idx.remove(&key);
            self.free_copies.push(copy_idx);
        }
    }

    #[inline]
    fn intern_copy(&mut self, key: usize, copy: T) -> u32 {
        if let Some(&idx) = self.key_to_idx.get(&key) {
            self.copies[idx as usize].count += 1;
            return idx;
        }
        let idx = if let Some(free) = self.free_copies.pop() {
            let slot = &mut self.copies[free as usize];
            slot.copy = Some(copy);
            slot.key = key;
            slot.count = 1;
            free
        } else {
            let idx = self.copies.len() as u32;
            self.copies.push(FastCopySlot { copy: Some(copy), key, count: 1 });
            idx
        };
        self.key_to_idx.insert(key, idx);
        idx
    }

    fn remove(&mut self, slot: usize) {
        if slot >= self.index.len() {
            return;
        }
        let idx = self.index[slot];
        if idx == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let idx = idx as usize;
        let (_, copy_idx, _, _) = self.dense.swap_remove(idx);
        if let Some(&(moved_slot, ..)) = self.dense.get(idx) {
            self.index[moved_slot as usize] = idx as u32;
        }
        self.release_copy(copy_idx);
    }

    fn set(&mut self, slot: u32, key: usize, range: Option<(T, u64, u64)>) {
        let slot_idx = slot as usize;
        let Some((copy, from, to)) = range else {
            self.remove(slot_idx);
            return;
        };
        if slot_idx >= self.index.len() {
            self.index.resize(slot_idx + 1, u32::MAX);
        }
        let idx = self.index[slot_idx];
        if idx == u32::MAX {
            let copy_idx = self.intern_copy(key, copy);
            self.index[slot_idx] = self.dense.len() as u32;
            self.dense.push((slot, copy_idx, from, to));
        } else {
            let entry = &mut self.dense[idx as usize];
            let old_copy_idx = entry.1;
            if self.copies[old_copy_idx as usize].key == key {
                entry.2 = from;
                entry.3 = to;
            } else {
                let new_copy_idx = self.intern_copy(key, copy);
                self.dense[idx as usize] = (slot, new_copy_idx, from, to);
                self.release_copy(old_copy_idx);
            }
        }
    }

    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut slot = part as usize;
        let step = parts as usize;
        while slot < self.index.len() {
            self.remove(slot);
            slot += step;
        }
    }

    /// Aggregates `(min(from), max(to))` per live copy via direct array indexing
    /// (zero hashing, zero per-slot refcount ops) and returns `(views, copies, bytes)`.
    fn collect_spans<F>(&self, spans_buf: &mut Vec<(u64, u64)>, mut emit: F) -> (u32, usize, u64)
    where
        F: FnMut(&T, u64, u64),
    {
        spans_buf.clear();
        spans_buf.resize(self.copies.len(), (u64::MAX, 0));
        for &(_, copy_idx, from, to) in &self.dense {
            let s = &mut spans_buf[copy_idx as usize];
            s.0 = s.0.min(from);
            s.1 = s.1.max(to);
        }
        let mut copies = 0usize;
        let mut bytes = 0u64;
        for (slot, &(from, to)) in self.copies.iter().zip(spans_buf.iter()) {
            if slot.count > 0 && from <= to {
                if let Some(copy) = slot.copy.as_ref() {
                    copies += 1;
                    bytes += to - from;
                    emit(copy, from, to);
                }
            }
        }
        (self.dense.len() as u32, copies, bytes)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.dense.len()
    }
}

/// Merges two strictly ascending `u32` slices into `out` without duplicates.
fn merge_sorted_unique(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            out.push(x);
            i += 1;
        } else if y < x {
            out.push(y);
            j += 1;
        } else {
            out.push(x);
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

/// Descriptor-derived references belong to the heap that produced them.
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    last_spans: usize,
    /// Copy-indexed fast path (`VICTORY_INDIRECT_HEAP_FAST=1`) + reusable scratch buffers.
    fast_ranges: FastHeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    slots_a: Vec<u32>,
    slots_b: Vec<u32>,
    slots_merged: Vec<u32>,
    spans_buf: Vec<(u64, u64)>,
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        if slot >= self.index.len() {
            return;
        }
        let idx = self.index[slot];
        if idx == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let idx = idx as usize;
        self.dense.swap_remove(idx);
        if let Some((moved_slot, _)) = self.dense.get(idx) {
            self.index[*moved_slot as usize] = idx as u32;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot_idx = slot as usize;
        let Some(range) = range else {
            self.remove(slot_idx);
            return;
        };
        if slot_idx >= self.index.len() {
            self.index.resize(slot_idx + 1, u32::MAX);
        }
        let idx = self.index[slot_idx];
        if idx == u32::MAX {
            self.index[slot_idx] = self.dense.len() as u32;
            self.dense.push((slot, range));
        } else {
            self.dense[idx as usize].1 = range;
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut slot = part as usize;
        let step = parts as usize;
        while slot < self.index.len() {
            self.remove(slot);
            slot += step;
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&idx| idx == u32::MAX)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }

    #[test]
    fn ihf_fast_heap_ranges_is_bit_identical_and_beats_hashmap() {
        use super::{FastHeapRanges, merge_sorted_unique};
        use std::collections::HashMap;
        use std::sync::Arc;

        // 1. Randomized bit-identical equivalence across 32 rounds of forget_part,
        // overwrites, removals, copy switches, and zero-length ranges.
        let copies: Vec<Arc<u64>> = (0..128).map(Arc::new).collect();
        let mut slow: HeapRanges<Arc<u64>> = HeapRanges::default();
        let mut fast: FastHeapRanges<Arc<u64>> = FastHeapRanges::default();
        let mut spans_buf = Vec::new();
        let mut rng = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for round in 0..32u64 {
            let part = (round % HEAP_ROUND) as u32;
            slow.forget_part(part, HEAP_ROUND as u32);
            fast.forget_part(part, HEAP_ROUND as u32);
            for _ in 0..250 {
                let slot = (next() % 1024) as u32;
                if next() % 5 == 0 {
                    slow.set(slot, None);
                    fast.set(slot, 0, None);
                } else {
                    let copy = copies[(next() % copies.len() as u64) as usize].clone();
                    let key = Arc::as_ptr(&copy) as usize;
                    let from = next() & 0xffff_f000;
                    let len = if next() % 17 == 0 { 0 } else { (next() & 0xfff) + 1 };
                    slow.set(slot, Some((copy.clone(), from, from + len)));
                    fast.set(slot, key, Some((copy, from, from + len)));
                }
            }
            let mut slow_spans: HashMap<u64, (u64, u64)> = HashMap::new();
            let mut slow_views = 0u32;
            for (c, from, to) in slow.ranges() {
                slow_views += 1;
                let e = slow_spans.entry(**c).or_insert((*from, *to));
                e.0 = e.0.min(*from);
                e.1 = e.1.max(*to);
            }
            let mut slow_vec: Vec<(u64, u64, u64)> = slow_spans.into_iter().map(|(id, (f, t))| (id, f, t)).collect();
            slow_vec.sort_unstable();
            let slow_bytes: u64 = slow_vec.iter().map(|(_, f, t)| t - f).sum();

            let mut fast_vec = Vec::new();
            let (fast_views, fast_copies, fast_bytes) = fast.collect_spans(&mut spans_buf, |c, f, t| {
                fast_vec.push((**c, f, t));
            });
            fast_vec.sort_unstable();
            assert_eq!(fast.len(), slow_views as usize);
            assert_eq!(fast_views, slow_views);
            assert_eq!(fast_copies, slow_vec.len());
            assert_eq!(fast_bytes, slow_bytes);
            assert_eq!(fast_vec, slow_vec);
        }

        // Verify merge_sorted_unique matches sort+dedup.
        let a = [0u32, 16, 32, 48, 64, 80, 96];
        let b = [1u32, 16, 33, 48, 96, 112];
        let mut merged = Vec::new();
        merge_sorted_unique(&a, &b, &mut merged);
        assert_eq!(merged, vec![0, 1, 16, 32, 33, 48, 64, 80, 96, 112]);

        // 2. Microbenchmark matching real gameplay scale (72,000 slots, 4,400 copies).
        let bench_copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let mut bench_slow: HeapRanges<Arc<u64>> = HeapRanges::default();
        let mut bench_fast: FastHeapRanges<Arc<u64>> = FastHeapRanges::default();
        for slot in 0..72_000u32 {
            let copy = &bench_copies[slot as usize * 7919 % 4400];
            let key = Arc::as_ptr(copy) as usize;
            let from = u64::from(slot) * 64;
            let to = from + 1024;
            bench_slow.set(slot, Some((copy.clone(), from, to)));
            bench_fast.set(slot, key, Some((copy.clone(), from, to)));
        }
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        let mut slow_sum = 0u64;
        for _ in 0..iters {
            let mut spans: crate::host::ByCopy<(Arc<u64>, u64, u64)> =
                HashMap::with_capacity_and_hasher(4400, Default::default());
            for (copy, from, to) in bench_slow.ranges() {
                let key = Arc::as_ptr(copy) as usize;
                let span = spans.entry(key).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            slow_sum += spans.values().map(|s| s.2 - s.1).sum::<u64>();
        }
        let slow_us = t0.elapsed().as_micros() as f64 / iters as f64;

        let mut fast_spans_buf = Vec::new();
        let mut fast_out = Vec::with_capacity(4400);
        let t1 = std::time::Instant::now();
        let mut fast_sum = 0u64;
        for _ in 0..iters {
            fast_out.clear();
            let (_, _, bytes) = bench_fast.collect_spans(&mut fast_spans_buf, |c, f, t| {
                fast_out.push((c.clone(), f, t));
            });
            fast_sum += bytes;
        }
        let fast_us = t1.elapsed().as_micros() as f64 / iters as f64;
        assert_eq!(fast_sum, slow_sum);
        eprintln!(
            "[bench] FastHeapRanges::collect_spans (72k slots / 4.4k copies): slow={slow_us:.1} us/pass, fast={fast_us:.1} us/pass ({:.2}x)",
            slow_us / fast_us.max(0.01)
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);
/// The last time an exhausted texture queue asked for idle reclamation.
static LAST_IDLE_RECLAIM: AtomicU64 = AtomicU64::new(0);
static IDLE_RECLAIM_REQUESTED: AtomicBool = AtomicBool::new(false);

fn idle_reclaim_due(now: u64, last: u64) -> bool {
    now.saturating_sub(last) >= 250
}

pub(crate) fn sweep_on_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_SWEEP_ON_FULL").is_some_and(|v| v == "1"))
}

fn request_idle_reclaim() {
    request_reclaim_at(crate::host::now_ms(), &LAST_IDLE_RECLAIM, &IDLE_RECLAIM_REQUESTED);
}

fn request_reclaim_at(now: u64, stamp: &AtomicU64, pending: &AtomicBool) {
    let last = stamp.load(Ordering::Relaxed);
    if idle_reclaim_due(now, last)
        && stamp
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        pending.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn take_idle_reclaim_request() -> bool {
    IDLE_RECLAIM_REQUESTED.swap(false, Ordering::Relaxed)
}

#[cfg(test)]
mod idle_reclaim_tests {
    use super::*;

    #[test]
    fn requests_coalesce_until_submission() {
        let last = AtomicU64::new(0);
        let pending = AtomicBool::new(false);
        request_reclaim_at(250, &last, &pending);
        request_reclaim_at(500, &last, &pending);
        assert!(pending.swap(false, Ordering::Relaxed));
        request_reclaim_at(501, &last, &pending);
        assert!(!pending.load(Ordering::Relaxed));
        request_reclaim_at(750, &last, &pending);
        assert!(pending.load(Ordering::Relaxed));
    }

    #[test]
    fn idle_reclaim_is_throttled_for_250_ms() {
        assert!(!idle_reclaim_due(249, 0));
        assert!(idle_reclaim_due(250, 0));
        assert!(idle_reclaim_due(500, 250));
        assert!(!idle_reclaim_due(200, 250));
    }
}

/// Textures a pass makes from their small levels for want of room at most
/// (`crate::resource::make_small`; 256 KiB each at most by default).
const SMALL_PER_PASS: u32 = 512;

/// Bytes (whole console layouts) of textures made small that a pass with room
/// lets grow to their levels at most (`crate::resource::grow_small`).
const GROW_PER_PASS: u64 = 64 << 20;
/// Free bytes of the texture pool kept when copies made small grow there with
/// the card short of room (`grow_small`).
const GROW_KEEP_FREE: u64 = 512 << 20;

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Next queue action after an unchanged post-upload recheck: always preserves
/// every remaining step of [`RECHECK_FRAMES`] so late non-aliased CPU or
/// DirectStorage fills (>4 frames after upload) are never dropped.
fn next_recheck_told(
    frame: u64,
    at: u64,
    len: u64,
    print: u64,
    looks: u8,
    uploaded: u64,
) -> crate::descriptor::host::Told {
    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
        Some(wait) => crate::descriptor::host::Told::Recheck(frame + wait, (at, len), print, looks + 1, uploaded),
        None => crate::descriptor::host::Told::Done(None),
    }
}

/// Slots with no host texture at all admitted just over the 72% room line.
pub(crate) static HEAP_TEXTURES_FIRST_FULL: AtomicU64 = AtomicU64::new(0);

/// First uploads are bounded in one window so a whole frame of faces cannot
/// commit together. The room check charges the texture's actual bytes: a
/// 12 KiB face must not reserve 64 MiB and shut out the other faces before
/// either the window or the 80% ceiling is near.
fn first_upload_window_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5000)
            .max(1)
    })
}

fn first_upload_window_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
    })
}

static FIRST_UPLOAD_WINDOW: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));

/// `fit`: as `crate::resource::room_for_first_upload`'s (the small textures
/// apart: the upload's own pool).
fn first_upload_reserve(bytes: u64, memory: Option<[u64; 4]>, reserve: u64, fit: Option<(u64, u64)>) -> bool {
    // A flat window meters upload traffic, including copies placed in
    // existing holes. Only the headroom-based window skips those copies.
    if fit.is_some_and(|(added, _)| added == 0) && !first_upload_window_explicit() {
        return true;
    }
    let now = crate::host::now_ms() / first_upload_window_ms();
    let cap = first_upload_window_cap(memory, reserve, fit);
    let mut window = FIRST_UPLOAD_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    first_upload_spend(&mut window, now, bytes, cap)
}

/// Without an explicit `VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB`, the window
/// spends the real headroom under the hard guards, not a flat 128 MiB. Each
/// upload is still checked against `room_for_first_upload`, so the 72% line
/// and 80% ceiling remain the binding limits as the window drains.
fn first_upload_window_cap(memory: Option<[u64; 4]>, reserve: u64, fit: Option<(u64, u64)>) -> u64 {
    if first_upload_window_explicit() {
        first_upload_window_bytes()
    } else {
        crate::resource::first_upload_headroom(memory, reserve, fit)
    }
}

fn first_upload_window_explicit() -> bool {
    static EXPLICIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXPLICIT.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB").is_some())
}

/// The accounting in [`first_upload_reserve`], kept separate so a test can
/// prove that small faces do not use a 64 MiB room-check floor as their cost.
fn first_upload_spend(window: &mut (u64, u64), now: u64, bytes: u64, cap: u64) -> bool {
    first_upload_spend_with(window, now, bytes, cap, refused_spends_nothing())
}

/// `VICTORY_FIRST_UPLOAD_REFUSED_FREE=1` (off by default; upstream e29da098,
/// issue #1496): a request past the cap that opens a window is refused and
/// spends nothing, so the smaller faces of the same window still go. Without
/// it the window is set to the cap whole and the rest of the window starved,
/// which matters more once first uploads are weighed by their real bytes
/// (`VICTORY_FIRST_UPLOAD_SIZED`) or by a fresh budget sample
/// (`VICTORY_FIRST_UPLOAD_FRESH`).
fn refused_spends_nothing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FIRST_UPLOAD_REFUSED_FREE").is_some_and(|v| v == "1"))
}

/// [`first_upload_spend`] with the switch passed in, for the tests.
fn first_upload_spend_with(window: &mut (u64, u64), now: u64, bytes: u64, cap: u64, refused_free: bool) -> bool {
    if window.0 != now || now.wrapping_sub(window.0) > 1 {
        let spent = if refused_free && bytes > cap { 0 } else { bytes.min(cap) };
        *window = (now, spent);
        return bytes <= cap;
    }
    let spent = window.1.saturating_add(bytes);
    if spent <= cap {
        window.1 = spent;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod first_upload_window_tests {
    /// Upstream e29da098's test, under `VICTORY_FIRST_UPLOAD_REFUSED_FREE`.
    #[test]
    fn a_refused_window_opener_starves_no_smaller_face() {
        let cap = 128 << 20;
        // A window of epoch 6; the request at 7 opens a new one (rollover).
        let mut window = (6, 5 << 20);
        assert!(!super::first_upload_spend_with(&mut window, 7, 256 << 20, cap, true));
        assert_eq!(window, (7, 0));
        assert!(super::first_upload_spend_with(&mut window, 7, 12 << 10, cap, true));
        assert_eq!(window.1, 12 << 10);
        // Without the switch, as before: the new window is spent whole and
        // the smaller face of the same window is refused.
        let mut window = (6, 5 << 20);
        assert!(!super::first_upload_spend_with(&mut window, 7, 256 << 20, cap, false));
        assert_eq!(window, (7, cap));
        assert!(!super::first_upload_spend_with(&mut window, 7, 12 << 10, cap, false));
    }

    use super::first_upload_spend;

    #[test]
    fn small_first_uploads_share_the_window_by_their_own_bytes() {
        let cap = 128 << 20;
        let mut window = (7, 0);
        assert!(first_upload_spend(&mut window, 7, 12 << 10, cap));
        assert!(first_upload_spend(&mut window, 7, 217 << 10, cap));
        let spent = (12 + 217) << 10;
        assert_eq!(window, (7, spent));
        assert!(first_upload_spend(&mut window, 7, 64 << 20, cap));
        let spent = spent + (64 << 20);
        assert_eq!(window.1, spent);
        assert!(!first_upload_spend(&mut window, 7, 64 << 20, cap));
        assert_eq!(window.1, spent, "a refused upload must not spend again");
        assert!(first_upload_spend(&mut window, 8, 64 << 20, cap));
    }

    #[test]
    fn a_ceiling_sized_window_admits_a_backlog() {
        let cap = 956 << 20;
        let mut window = (7, 0);
        let each = 217 << 10;
        for _ in 0..4000 {
            assert!(first_upload_spend(&mut window, 7, each, cap));
        }
        let spent = window.1;
        assert_eq!(spent, 4000 * each);
        assert!(!first_upload_spend(&mut window, 7, cap - spent + 1, cap));
    }
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// `VICTORY_FIRST_UPLOAD_SIZED=1` (upstream #1771, 5b6d31ec): a first upload
/// past the room line is weighed by its texture's real bytes when the slot
/// shows a texture object the title fills (it was weighed as 1 byte: 736,542
/// such admissions in 25 minutes on a 4070 Ti 12 GB), and a slot that shows
/// a placed buffer is not a texture to hold back for room.
fn first_upload_sized() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FIRST_UPLOAD_SIZED").is_some_and(|v| v == "1"))
}

/// Whether the card's budget and use that a pass over textures picked by
/// index weighs first uploads against are asked again after each upload it
/// asks room for (`VICTORY_FIRST_UPLOAD_FRESH=1`, upstream #1805 c146c120;
/// off: the room is asked again, but first uploads keep weighing the sample
/// taken when the pass began, so a pass that admitted thousands of them in
/// the owner's session of 2026-11-29 judged each by the card's use before the
/// first).
fn first_upload_fresh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FIRST_UPLOAD_FRESH").is_some_and(|v| v == "1"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, the frames the oldest due one has waited, and those
/// uploaded whole that wait for a look again.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the start (`VICTORY_PARTLY_CLAMP=1`): placed textures clamped to their
/// first whole level, and times a clamped texture expanded toward more detail
/// (or all levels) after upload.
pub(crate) static PARTLY_CLAMPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Deferred `VICTORY_PARTLY_CLAMP=1` expansions (`LevelMove::More`) waiting for
/// the GPU submission carrying their upload to finish before lowering
/// `Resource::host.partly` (`show_whole_from`) and remaking descriptor slots.
/// Entries are `(after_submission, texture_ptr, from_level, address)`.
static PENDING_UNCLAMP: std::sync::Mutex<Vec<(u64, usize, u32, u64)>> =
    std::sync::Mutex::new(Vec::new());

fn take_ready_unclamps(
    pending: &mut Vec<(u64, usize, u32, u64)>,
    finished: u64,
) -> Vec<(usize, u32, u64)> {
    let mut ready = Vec::new();
    pending.retain(|&(after, texture, from, address)| {
        if after <= finished {
            ready.push((texture, from, address));
            false
        } else {
            true
        }
    });
    ready
}

/// Applies every `LevelMove::More` expansion whose upload submission has
/// completed (`after <= finished`) and queues its address for slot remake
/// right before `HostHeap::texture_views_remade()`.
fn drain_pending_unclamp() {
    let ready = {
        let mut pending = PENDING_UNCLAMP.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return;
        }
        let finished = crate::host::submissions().1;
        take_ready_unclamps(&mut pending, finished)
    };
    for (texture, from, address) in ready {
        crate::resource::show_whole_from(texture as This, from);
        PARTLY_CLAMPED[1].fetch_add(1, Ordering::Relaxed);
        crate::descriptor::host::levels_changed(address);
    }
}

/// Evaluates `VICTORY_PARTLY_CLAMP=1` for a placed texture slot.
/// - `LevelMove::Fewer` (clamping away unmapped finer mips) applies at once
///   via `show_whole_from` and schedules a slot remake.
/// - `LevelMove::More` (expanding back toward mip 0 once full residency is
///   mapped) returns `Some((texture_ptr, to_level, address))` so the caller
///   applies it only after the upload finishes on the GPU.
fn check_partly_clamp(
    list: &HostList,
    held: &Option<crate::descriptor::HeldView>,
    sized: bool,
    partly: Option<u64>,
) -> Option<(usize, u32, u64)> {
    if !crate::resource::partly_clamp() || (partly.is_none() && !crate::resource::any_partly_clamped()) {
        return None;
    }
    let Some((View::Placed(false, resource, desc), _)) = held else {
        return None;
    };
    if sized && resource[0] == 1 {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let first = crate::resource::first_mip(desc);
    let whole_level = partly.and_then(|mapped| {
        let level = crate::resource::first_whole_level(resource, first, mapped);
        (level > first).then_some(level)
    });
    let texture = if whole_level.is_some() {
        crate::resource::texture_at(address, resource)
    } else {
        crate::resource::texture_at_made(address, resource)
    };
    let texture = texture?;
    let was = crate::resource::shown_whole_from(texture);
    let (to, dir) = crate::resource::next_shown_level(was, first, whole_level);
    match dir {
        // Fewer levels shown: safe at once, whatever is on the card.
        // Every slot that shows the texture is made again from its own
        // record when this list has run.
        crate::resource::LevelMove::Fewer => {
            crate::resource::show_whole_from(texture, to);
            PARTLY_CLAMPED[0].fetch_add(1, Ordering::Relaxed);
            list.defer_host(move || crate::descriptor::host::levels_changed_after(address));
            None
        }
        // More levels shown: only once the upload that fills them has
        // finished on the GPU.
        crate::resource::LevelMove::More => Some((texture as usize, to, address)),
        crate::resource::LevelMove::Same => None,
    }
}

/// Schedules a `LevelMove::More` expansion to apply only once `list`'s GPU
/// submission has finished (`after <= finished`), preventing concurrent SRV
/// creation from sampling unuploaded finer mips while the upload is in flight.
fn defer_partly_expand(list: &HostList, (texture, from, address): (usize, u32, u64)) {
    list.defer_host(move || {
        let after = crate::host::submissions().0;
        PENDING_UNCLAMP
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((after, texture, from, address));
        // Also register in `RESHOWN_AFTER` so `needs_gpu_settle_for_bake()`
        // settles if a decoration bake needs the expanded mips before the next
        // texture pass drains `PENDING_UNCLAMP`.
        crate::descriptor::host::levels_changed_after(address);
    });
}

/// Whether a non-aliased `title_written` bake source whose slot already binds
/// the exact current `HostTexture` (`other_bytes`) can upload inline on the
/// bake draw's own `HostList` instead of triggering a synchronous `bake_list`
/// submission (`gpu.execute_sync_internal`, which holds `host.submitted.lock()`
/// across a full `WHY_SYNC` GPU drain).
#[inline]
fn bake_inline_other_bytes_eligible(
    shown: bool,
    had_copy: bool,
    shows_other: bool,
    aliased: bool,
    title_written: bool,
    host_wrote: bool,
    on_bake_list: bool,
) -> bool {
    shown && had_copy && !shows_other && !aliased && title_written && !host_wrote && !on_bake_list
}

/// Whether a non-`ahead` texture-pass upload actually recorded (or did not
/// require) a GPU copy onto `list`, so scheduling `texture_slot_show_after` /
/// `texture_slot_flip` / `defer_partly_expand` will not flip the descriptor
/// slot onto un-uploaded VRAM.
fn texture_pass_upload_recorded(
    was_listed: bool,
    staged_now: bool,
    resource: This,
) -> bool {
    was_listed
        || staged_now
        || crate::texture::host_wrote(resource as usize)
        || crate::resource::is_aliased(resource)
        || crate::resource::texture_memory(resource)
            .and_then(|(_, d)| crate::resource::texture_layout(&d))
            .is_none()
}

/// Microseconds the pass over textures picked by index spent, since the
/// last 5-second line, on: looks again at slots uploaded whole (a
/// fingerprint of 48 KiB), asking how much of a texture's memory is mapped,
/// asking whether a host copy holds what memory holds (a digest of all of
/// it), staging uploads (`readable`); the passes in all; making host copies
/// (`resource::host_resource`: creation, residency); and making the slots'
/// views (`mirror`, the placed texture's resource). In the first runs with
/// the line (2026-11-26 16:52) the first four were a third of the passes'
/// time. The pass stops at `VICTORY_TEXTURE_STAGE_MS` (16 in
/// the launcher), and in play it ran 18-20 ms a frame for about 20
/// textures: these say what took the time.
/// In nanoseconds: in microseconds each call lost what it took below the
/// next whole one, and a slot asks five or six such short questions.
pub(crate) static HEAP_TEXTURE_NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `f`'s result, its time added to [`HEAP_TEXTURE_NANOS`]' place `slot`.
fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_NANOS[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Nanoseconds of the pass over textures picked by index outside the parts
/// of [`HEAP_TEXTURE_NANOS`], since the last 5-second line (2026-11-26 in a
/// cutscene: 846 of 1,408 ms were none of those): telling the queue what
/// came of each slot (`TextureQueue`, its lock included); reading the slots'
/// records (the view a slot holds, what its host slot was made from);
/// fingerprints made after an upload or a look that found the host copy
/// the same (for the looks again, `RECHECK_FRAMES`); handing first uploads
/// to the copy queue ahead (`texture::ahead`: the staging buffer is made
/// here); slots shown after their upload, flipped, or made at once; asking
/// whether a staged texture's memory is all there (`texture::staged`); the
/// other checks of an upload (the device, the staging map, the commit
/// reserve); and the pass's work before its loop over the slots (not in
/// [`HEAP_TEXTURE_NANOS`]' place 4: what was due made due, the slots due
/// found and ordered, the flips and remade views of earlier uploads).
pub(crate) static HEAP_TEXTURE_REST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place `slot`.
fn rest<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_REST[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Slots the pass took up since the last 5-second line, and what came of
/// them: looked at again after an upload and found unchanged; memory not
/// mapped; no more of it mapped than at its upload in part; nothing to
/// bring up to date (a texture the host writes, no texture); held back for
/// want of room on the card; the host copy held those bytes; uploaded by
/// the copy queue ahead; uploaded in the pass's list; read through tables
/// (the draws upload it). Places: [`slot_outcome`].
pub(crate) static HEAP_TEXTURE_SLOTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Places of [`HEAP_TEXTURE_SLOTS`].
mod slot_outcome {
    pub(super) const TAKEN: usize = 0;
    pub(super) const UNCHANGED: usize = 1;
    pub(super) const AWAY: usize = 2;
    pub(super) const NO_MORE: usize = 3;
    pub(super) const NOTHING: usize = 4;
    pub(super) const HELD: usize = 5;
    pub(super) const SAME: usize = 6;
    pub(super) const AHEAD: usize = 7;
    pub(super) const LISTED: usize = 8;
    pub(super) const TABLED: usize = 9;
}

fn outcome(which: usize) {
    HEAP_TEXTURE_SLOTS[which].fetch_add(1, Ordering::Relaxed);
}

/// Whether the pass over textures picked by index tells the queue what came
/// of its slots a batch at a time ([`Tells`]), and takes what the queue
/// knows of a slot looked at again with the slots due
/// (`HostHeap::texture_slots_due_known`; `VICTORY_QUEUE_BATCH=0`: each told
/// and asked at its turn, a take of the queue's lock each, as before).
fn queue_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_BATCH").is_none_or(|v| v != "0"))
}

/// Whether `held` already points to a live `HostTexture` in VRAM covering the
/// view's requested mip level (0 new VRAM needed to bind this slot/view).
fn view_already_has_copy(
    held: &Option<crate::descriptor::HeldView>,
    existing_copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
) -> bool {
    match held {
        Some((View::Placed(false, resource, desc), _)) if resource[0] != 1 => {
            if let Some(copy) = existing_copy
                && copy.base == 0
            {
                return true;
            }
            let first = crate::resource::first_mip(desc);
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::placed_host_covers(resource, address, first)
        }
        Some((View::Shader(object, _), _)) => crate::resource::made_copy(*object as This).is_some(),
        _ => false,
    }
}

/// Additional DXGI local VRAM bytes required to place `held` (`Some(0)` when an
/// existing covering host copy or an already-committed ripe pool hole fits it).
fn reserve_new_bytes_for_view(held: &Option<crate::descriptor::HeldView>, placed_len: u64) -> Option<u64> {
    if let Some((View::Placed(false, resource, desc), _)) = held
        && resource[0] != 1
    {
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        let first = crate::resource::first_mip(desc);
        if let Some(added) = crate::resource::placed_added_card_bytes(resource, address, first) {
            return Some(added);
        }
    }
    crate::resource::reserve_widest_added(placed_len)
}

/// What the pass over textures picked by index found of its slots, told to
/// the queue [`Tells::BATCH`] slots at a time and when the pass ends
/// (`HostHeap::texture_slots_told`): a take of the queue's lock for a batch,
/// where each slot took it once or twice (90,000-250,000 slots in 5 s of a
/// cutscene, coolfox-20261126-233017, while the recording threads took it for
/// every record they made). A slot's entry is told of after a few more slots'
/// work, as it would be if the pass's thread had been held up for that long;
/// the queue drops what is told of a write that is not the one it holds
/// (`TextureQueue::same`), as before. With [`queue_batch`] off, each at once.
struct Tells<'a> {
    host: &'a crate::descriptor::host::HostHeap,
    told: Vec<(u32, u64, u64, crate::descriptor::host::Told)>,
    desc_fast: bool,
}

thread_local! {
    static TELLS_SCRATCH: std::cell::RefCell<Vec<(u32, u64, u64, crate::descriptor::host::Told)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl<'a> Tells<'a> {
    /// Few slots' work (some microseconds each), so that a pass that takes
    /// the slots due meanwhile on another thread finds few of these told
    /// late.
    const BATCH: usize = 64;
    const BATCH_SNAPSHOT: usize = 256;

    fn new(host: &'a crate::descriptor::host::HostHeap) -> Self {
        let desc_fast = crate::descriptor::desc_slot_fast();
        let told = if desc_fast {
            let mut v = TELLS_SCRATCH.with_borrow_mut(std::mem::take);
            v.clear();
            if v.capacity() < Self::BATCH_SNAPSHOT {
                v.reserve(Self::BATCH_SNAPSHOT - v.len());
            }
            v
        } else {
            Vec::with_capacity(Self::BATCH)
        };
        Self { host, told, desc_fast }
    }

    fn tell(&mut self, index: u32, write: u64, what: crate::descriptor::host::Told) {
        use crate::descriptor::host::Told;
        let host = self.host;
        if !queue_batch() {
            rest(0, || match what {
                Told::Done(again) => host.texture_slot_done(index, write, again),
                Told::Recheck(due, at, print, looks, uploaded) => {
                    host.texture_slot_recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(frame, most) => host.texture_slot_later(index, write, frame, most),
                Told::ParkAway(frame, most, immediate) => {
                    host.texture_slot_park_away(index, write, frame, most, immediate);
                }
                Told::Held(due) => host.texture_slot_held(index, write, due),
            });
            return;
        }
        self.told.push((index, write, crate::frame::current(), what));
        let limit = if self.desc_fast || crate::descriptor::host::queue_snapshot_active() {
            Self::BATCH_SNAPSHOT
        } else {
            Self::BATCH
        };
        if self.told.len() >= limit {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if !self.told.is_empty() {
            let host = self.host;
            rest(0, || host.texture_slots_told(&mut self.told));
        }
    }
}

impl Drop for Tells<'_> {
    fn drop(&mut self) {
        self.flush();
        if self.desc_fast {
            let mut v = std::mem::take(&mut self.told);
            v.clear();
            if v.capacity() > 1024 {
                v.shrink_to(1024);
            }
            TELLS_SCRATCH.with_borrow_mut(|slot| {
                if slot.capacity() < v.capacity() {
                    *slot = v;
                }
            });
        }
    }
}

/// Of [`HEAP_TEXTURE_REST`]' place 4 (slots shown after their upload,
/// flipped or made at once), since the last 5-second line: nanoseconds and
/// calls of slots made at once (`HostHeap::mirror` by the pass), of slots
/// shown after their upload (`texture_slot_show_after`), and of slots
/// flipped (`texture_slot_flip`, or made at once as they show an earlier
/// view of the same texture): [ns made, ns after, ns flipped, made, after,
/// flipped].
pub(crate) static HEAP_TEXTURE_SHOWN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place 4 and to
/// [`HEAP_TEXTURE_SHOWN`]' place `which`.
fn shown<T>(which: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let ns = started.elapsed().as_nanos() as u64;
    HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[which].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[3 + which].fetch_add(1, Ordering::Relaxed);
    out
}

/// Of the slots the pass found nothing to bring up to date for
/// ([`slot_outcome::NOTHING`]), since the last 5-second line: views of a
/// texture object the host renders to or writes (the queue held them for
/// nothing: a host texture is never uploaded); slots with no texture view
/// or no texture the host can make; slots whose host texture is the host's
/// own (a target, depth or unordered access texture placed in title
/// memory); and of all these, the ones the pass made at once.
pub(crate) static HEAP_TEXTURE_NOTHING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of [`HEAP_TEXTURE_REST`]' place 7 (the passes' work before their loops),
/// since the last 5-second line, in nanoseconds: slots made due (room on the
/// card again, memory mapped, unmapped or written, levels waiting); views
/// made again and slots flipped after earlier uploads; the slots due taken
/// from the queue and ordered. (The rest of it: budgets, counts, the card
/// accounting line.)
pub(crate) static HEAP_TEXTURE_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`HEAP_TEXTURE_BEFORE`]' place `slot`.
fn before<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_BEFORE[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Passes since the last 5-second line by kind (the frame's, from
/// [`State::heap_buffers`]; the early one at a frame's first draw; before a
/// bake draw), their loops' nanoseconds by kind, and the passes that stopped
/// at their time and at their bytes.
pub(crate) static HEAP_TEXTURE_PASSES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool, vehicle_stage: bool) -> Option<u64> {
    root_view_ex(list, address, srv, vehicle_stage).map(|(gpu, _)| gpu)
}

/// As [`root_view`], also returning whether the resulting GPU address is
/// cacheable for the remainder of the current `HostList::epoch()`.
fn root_view_ex(list: &HostList, address: u64, srv: bool, vehicle_stage: bool) -> Option<(u64, bool)> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    // (`VICTORY_STREAM_BOUND`: a root SRV reaches up to the next live texture;
    // `VICTORY_VEHICLE_STREAM_SAFE`: cross-cell lookahead + 4 MiB geometry reach.)
    let shadow = if srv {
        crate::shadow::find_stream_for(address, vehicle_stage)?
    } else {
        crate::shadow::find(address, 1)?
    };
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some((gpu, true));
    }
    if let Some((_, gpu)) = list.place_constant(address as usize, len as usize) {
        return Some((gpu, false));
    }
    list.fill_scratch(address as *const u8, len).map(|gpu| (gpu, false))
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Sets root argument `slot`: whether that changed it.
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

/// [`State::rebinds`]'s counts: of root constants, of the rest.
const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    let fast = crate::heap_marks::indirect_heap_fast();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep {
        passes,
        ranges,
        unwatched,
        last_spans,
        fast_ranges,
        slots_a,
        slots_b,
        slots_merged,
        spans_buf,
    } = &mut *kept;
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let slow_slots;
    let slots: &[u32] = if fast {
        if all {
            fast_ranges.clear();
            host.buffer_changes_into(slots_b);
            host.buffer_slots_into(slots_a);
            slots_a.as_slice()
        } else if heap_spread() {
            let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
            fast_ranges.forget_part(part, parts);
            host.buffer_slots_of_into(part, parts, slots_a);
            host.buffer_changes_into(slots_b);
            if slots_b.is_empty() {
                slots_a.as_slice()
            } else {
                merge_sorted_unique(slots_a, slots_b, slots_merged);
                slots_merged.as_slice()
            }
        } else {
            host.buffer_changes_into(slots_a);
            slots_a.as_slice()
        }
    } else {
        let changed = host.buffer_changes();
        slow_slots = if all {
            ranges.clear();
            host.buffer_slots()
        } else if heap_spread() {
            // The written ones, and this pass's part of the others.
            let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
            ranges.forget_part(part, parts);
            let mut slots = host.buffer_slots_of(part, parts);
            slots.extend(changed);
            slots
        } else {
            changed
        };
        slow_slots.as_slice()
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |batch: &mut Option<crate::descriptor::host::QueueFlusher<'_>>, index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let handle = heap.handle(index)?;
        let (view, _refs) = match batch.as_mut() {
            Some(batch) => batch.mirror(index, handle, true)?,
            None => host.mirror(index, handle, true)?,
        };
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let batch_on = crate::descriptor::host::queue_snapshot_active();
    if fast && slots.len() <= AT_A_TIME {
        let mut batch = batch_on.then(|| crate::descriptor::host::QueueFlusher::new(host));
        for &index in slots {
            let range = look(&mut batch, index).map(|(range, written)| {
                if written {
                    unordered.push(range.clone());
                }
                range
            });
            let key = range.as_ref().map_or(0, |(s, _, _)| std::sync::Arc::as_ptr(s) as usize);
            fast_ranges.set(index, key, range);
        }
        drop(batch);
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            tracing::error!(why, "the host device went while buffer views of the heap were made");
            crate::host::log_removal_context();
        }
    } else {
        let num_parts = slots.len().div_ceil(AT_A_TIME);
        let found: Vec<std::sync::OnceLock<Vec<_>>> = (0..num_parts).map(|_| Default::default()).collect();
        crate::land::each_view(false, num_parts, &|n| {
            let start = n * AT_A_TIME;
            let end = (start + AT_A_TIME).min(slots.len());
            let mut batch = batch_on.then(|| crate::descriptor::host::QueueFlusher::new(host));
            let looked: Vec<_> = slots[start..end].iter().map(|&index| (index, look(&mut batch, index))).collect();
            let _ = found[n].set(looked);
        });
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            tracing::error!(why, "the host device went while buffer views of the heap were made");
            crate::host::log_removal_context();
        }
        for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
            let range = shows.map(|(range, written)| {
                if written {
                    unordered.push(range.clone());
                }
                range
            });
            if fast {
                let key = range.as_ref().map_or(0, |(s, _, _)| std::sync::Arc::as_ptr(s) as usize);
                fast_ranges.set(index, key, range);
            } else {
                ranges.set(index, range);
            }
        }
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let (views, copies, bytes, found) = if fast {
        let mut found = Vec::with_capacity(*last_spans);
        let (views, copies, bytes) = if every > 1 {
            let mut next_unwatched = std::collections::HashMap::with_capacity_and_hasher(unwatched.len(), Default::default());
            let res = fast_ranges.collect_spans(spans_buf, |shadow, from, to| {
                if shadow.unwatched() {
                    let id = shadow.id();
                    if let Some(&(last, low, high)) = unwatched.get(&id)
                        && frame >= last && frame - last < every && low <= from && to <= high
                    {
                        next_unwatched.insert(id, (last, low, high));
                        return;
                    }
                    next_unwatched.insert(id, (frame, from, to));
                }
                let end = to.min(from + shadow.left(from));
                found.push((shadow.clone(), from, end));
            });
            *unwatched = next_unwatched;
            res
        } else {
            if !unwatched.is_empty() {
                unwatched.clear();
            }
            fast_ranges.collect_spans(spans_buf, |shadow, from, to| {
                let end = to.min(from + shadow.left(from));
                found.push((shadow.clone(), from, end));
            })
        };
        *last_spans = copies;
        (views, copies, bytes, found)
    } else {
        // Per host copy, the span its picked views cover.
        let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
            std::collections::HashMap::with_capacity_and_hasher(*last_spans, Default::default());
        let mut views = 0u32;
        for (shadow, from, to) in ranges.ranges() {
            views += 1;
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        let copies = spans.len();
        *last_spans = copies;
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        let mut found = Vec::with_capacity(spans.len());
        if every > 1 {
            let mut next_unwatched = std::collections::HashMap::with_capacity_and_hasher(unwatched.len(), Default::default());
            for (_, (shadow, from, to)) in spans {
                if shadow.unwatched() {
                    let id = shadow.id();
                    if let Some(&(last, low, high)) = unwatched.get(&id)
                        && frame >= last && frame - last < every && low <= from && to <= high
                    {
                        next_unwatched.insert(id, (last, low, high));
                        continue;
                    }
                    next_unwatched.insert(id, (frame, from, to));
                }
                let end = to.min(from + shadow.left(from));
                found.push((shadow, from, end));
            }
            *unwatched = next_unwatched;
        } else {
            if !unwatched.is_empty() {
                unwatched.clear();
            }
            for (_, (shadow, from, to)) in spans {
                let end = to.min(from + shadow.left(from));
                found.push((shadow, from, end));
            }
        }
        (views, copies, bytes, found)
    };
    let slot_count = slots.len();
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slot_count,
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n, true);
        }
        self.pipeline = pipeline as usize;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.card_target = crate::host::card_times::Kind::DrawSmall;
        self.depth_state = 0;
        self.state_sync.invalidate();
        self.topology = 0;
        self.topology_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.targets_set = false;
        self.host_targets = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.clear_batch();
        self.batch_list = (0, 0);
        self.window_list = (0, 0);
        self.last_indirect = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.ambient_gathered = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.host_list = (0, 0);
        self.root_args.clear();
        self.compute_root_args.clear();
        self.host_dyn.clear();
        self.fresh_tables.clear();
        self.fresh_tables_cast_gen = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.clear_uav_slots.clear();
        self.tables_gone = false;
        self.recording = 0;
        self.rebinds = [0; 2];
        if let Some(fast) = &mut self.fast {
            fast.reset();
        }
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let already = self.topology_set && self.topology == topology;
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_TOPOLOGY) && already {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_TOPOLOGY);
        }
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        if crate::root_args::state_dedup_on() {
            self.follow_host_list(list);
            if !self.host_dyn.topology(host as i32) {
                return;
            }
        }
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.rebound(OTHERS, self.pipeline != pipeline as usize);
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    /// The title changed (`changed`) what the next draw or dispatch binds:
    /// root constants ([`CONSTANTS`]) or the rest ([`OTHERS`]).
    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    /// The times the title changed what the next draw or dispatch binds:
    /// root constants, and the rest (pipeline, heaps, tables, root views,
    /// vertex and index buffers). Setting what is set changes nothing
    /// ([`crate::indirect::merge`]).
    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = if crate::pm4_fast::on() {
            self.fast_mut().bank_mut(compute).set_table(slot, handle)
        } else {
            set(self.roots(compute), slot, Root::Table(handle))
        };
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = if crate::pm4_fast::on() {
            self.fast_mut().bank_mut(compute).set_view(slot, address)
        } else {
            set(self.roots(compute), slot, Root::View(address))
        };
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constant_one(&mut self, compute: bool, slot: u32, value: u32, offset: u32) {
        let changed = self
            .fast_mut()
            .bank_mut(compute)
            .set_constant_one(slot, value, offset);
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        if crate::pm4_fast::on() {
            let changed = self
                .fast_mut()
                .bank_mut(compute)
                .set_constants(slot, values, offset);
            self.rebound(CONSTANTS, changed);
            return;
        }
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            changed = set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let fast = crate::pm4_fast::on();
        let mut changed = false;
        let mut dirty_mask = 0u32;
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx) {
                if *slot != *v {
                    changed = true;
                    *slot = *v;
                    if fast && idx < 32 {
                        dirty_mask |= 1u32 << idx;
                    }
                }
            }
        }
        if dirty_mask != 0 {
            let f = self.fast_mut();
            f.vb_dirty |= dirty_mask;
            f.vb_refreshed_mask &= !dirty_mask;
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let fast = crate::pm4_fast::on();
        let mut changed = false;
        let mut dirty_mask = 0u32;
        for (idx, slot) in self
            .vertex
            .iter_mut()
            .enumerate()
            .skip(start as usize)
            .take(count as usize)
        {
            if *slot != VertexView::default() {
                changed = true;
                *slot = VertexView::default();
                if fast && idx < 32 {
                    dirty_mask |= 1u32 << idx;
                }
            }
        }
        if dirty_mask != 0 {
            let f = self.fast_mut();
            f.vb_dirty |= dirty_mask;
            f.vb_refreshed_mask &= !dirty_mask;
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let index = view.copied().unwrap_or_default();
        let changed = self.index != index;
        if changed && crate::pm4_fast::on() {
            let f = self.fast_mut();
            f.ib_dirty = true;
            f.ib_refreshed = false;
        }
        self.rebound(OTHERS, changed);
        self.index = index;
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let pm4_fast = crate::pm4_fast::on();
        let prev_targets_synced = self.state_sync.targets_synced;
        let prev_targets_epoch = self.state_sync.targets_epoch;
        let prev_last_depth_state = self.state_sync.last_depth_state;
        let prev_depth_epoch = self.state_sync.depth_epoch;
        let prev_list_ptr = self.state_sync.list_ptr;
        let prev_depth = self.depth;
        let prev_depth_state = self.depth_state;
        let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.state_sync.invalidate();
        self.targets.clear();
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let bind_cache = *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"));
        if (crate::host::fast_alloc() || pm4_fast) && handles.len() <= 8 {
            let mut views: [(Option<&'static ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>); 8] =
                [const { (None, None) }; 8];
            let mut keys: [TargetKey; 8] = [TargetKey::default(); 8];
            let mut count = 0usize;
            for &h in handles {
                let Some(record) = crate::descriptor::rtv_record(h) else {
                    once!(
                        handle = format_args!("{h:#x}"),
                        "render target without a recorded view"
                    );
                    continue;
                };
                let Some(texture) = crate::resource::host_resource(record.resource) else {
                    let null = record
                        .desc()
                        .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                    if let Some(desc) = null {
                        views[count] = (None, Some(desc));
                        keys[count] = (0, record.key());
                        count += 1;
                    }
                    continue;
                };
                self.targets.push(record.resource as usize);
                #[cfg(feature = "diagnostics")]
                crate::capture::note_target(record.resource);
                views[count] = (Some(texture), record.desc());
                keys[count] = (texture.as_raw() as usize, record.key());
                count += 1;
            }
            self.depth = 0;
            self.depth_state = DEPTH_WRITE;
            let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
                let texture = crate::resource::host_resource(record.resource)?;
                self.depth = record.resource as usize;
                self.depth_state = depth_state(texture, record.depth_desc().as_ref());
                if crate::resource::depth_and_unordered(record.resource) {
                    crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                crate::capture::note_target(record.resource);
                Some((texture, record))
            });
            let views = &views[..count];
            let keys = &keys[..count];
            if crate::host::card_times::on() {
                // SAFETY: plain queries of live host textures.
                let widths = views.iter().filter_map(|(texture, _)| *texture).map(|t| unsafe { t.GetDesc() }.Width);
                self.card_target = crate::host::card_times::draw_kind(widths, dsv.is_some());
            }
            let dsv_key = dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key()));
            if bind_cache
                && self.host_targets.as_ref().is_some_and(|(prev_keys, prev_dsv)| {
                    prev_keys.as_slice() == keys && *prev_dsv == dsv_key
                })
            {
                if pm4_fast && self.host_list == list_key {
                    let epoch = list.epoch();
                    let sync_fix = crate::flicker_diag::state_sync_fix();
                    let state_epoch = if sync_fix || crate::flicker_diag::on() {
                        list.state_epoch()
                    } else {
                        0
                    };
                    if let Some(fast) = &self.fast {
                        if prev_targets_synced
                            && fast.targets_sync_epoch == epoch
                            && (!sync_fix || (prev_list_ptr == list_key.0 && prev_targets_epoch == state_epoch))
                        {
                            self.state_sync.mark_targets_synced(list_key.0, state_epoch);
                        }
                        if prev_last_depth_state != 0
                            && fast.depth_sync_epoch == epoch
                            && self.depth == prev_depth
                            && self.depth_state == prev_depth_state
                            && (!sync_fix || (prev_list_ptr == list_key.0 && prev_depth_epoch == state_epoch))
                        {
                            self.state_sync.list_ptr = list_key.0;
                            self.state_sync.last_depth_state = prev_last_depth_state;
                            self.state_sync.depth_epoch = state_epoch;
                        }
                    }
                }
                return;
            }
            match &mut self.host_targets {
                Some((prev_keys, prev_dsv)) => {
                    prev_keys.clear();
                    prev_keys.extend_from_slice(keys);
                    *prev_dsv = dsv_key;
                }
                slot @ None => {
                    *slot = Some((keys.to_vec(), dsv_key));
                }
            }
            let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
            let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
            for (dst, &(texture, ref desc)) in rtvs.iter_mut().zip(views.iter()) {
                *dst = host.rtv(texture, desc.as_ref());
            }
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.OMSetRenderTargets(
                    views.len() as u32,
                    (!views.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
            return;
        }
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        if crate::host::card_times::on() {
            // SAFETY: plain queries of live host textures.
            let widths = views.iter().filter_map(|(texture, _)| *texture).map(|t| unsafe { t.GetDesc() }.Width);
            self.card_target = crate::host::card_times::draw_kind(widths, dsv.is_some());
        }
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        if bind_cache && self.host_targets.as_ref() == Some(&now) {
            return;
        }
        self.host_targets = Some(now);
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        if views.len() <= 8 {
            let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
            for (dst, &(texture, ref desc)) in rtvs.iter_mut().zip(views.iter()) {
                *dst = host.rtv(texture, desc.as_ref());
            }
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.OMSetRenderTargets(
                    views.len() as u32,
                    (!views.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
        } else {
            let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.OMSetRenderTargets(
                    rtvs.len() as u32,
                    (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let same = crate::pm4_fast::viewports_bit_eq(&self.viewports, viewports);
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_VIEWPORTS) && same {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_VIEWPORTS);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        if crate::root_args::state_dedup_on() {
            self.follow_host_list(list);
            if !self.host_dyn.viewports(viewports) {
                return;
            }
        }
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let same = crate::pm4_fast::rects_eq(&self.scissors, rects);
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_SCISSORS) && same {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_SCISSORS);
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            let stack_full = [full; 16];
            let heap_full;
            let full_rects: &[RECT] = if rects.len() <= stack_full.len() {
                &stack_full[..rects.len()]
            } else {
                heap_full = vec![full; rects.len()];
                &heap_full
            };
            if crate::root_args::state_dedup_on() {
                self.follow_host_list(list);
                if !self.host_dyn.scissors(full_rects) {
                    return;
                }
            }
            crate::draw::scissors(list, full_rects);
            return;
        }
        if crate::root_args::state_dedup_on() {
            self.follow_host_list(list);
            if !self.host_dyn.scissors(rects) {
                return;
            }
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let same = crate::pm4_fast::opt_f32x4_bit_eq(self.blend, next);
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_BLEND) && same {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_BLEND);
            self.blend = next;
        } else {
            self.blend = next;
            if crate::root_args::state_dedup_on() {
                self.follow_host_list(list);
                if !self.host_dyn.blend_factor(factor) {
                    return;
                }
            }
        }
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let same = self.stencil == Some(reference);
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_STENCIL) && same {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_STENCIL);
        }
        self.stencil = Some(reference);
        if crate::root_args::state_dedup_on() {
            self.follow_host_list(list);
            if !self.host_dyn.stencil_ref(reference) {
                return;
            }
        }
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = Some([min, max]);
        if crate::pm4_fast::on() {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            let same = crate::pm4_fast::opt_f32x2_bit_eq(self.depth_bounds, next);
            let fast = self.fast_mut();
            if fast.ff_check(list_key, crate::pm4_fast::FF_DEPTH_BOUNDS) && same {
                return;
            }
            fast.ff_mark(list_key, crate::pm4_fast::FF_DEPTH_BOUNDS);
        }
        self.depth_bounds = next;
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.end_kept_batch();
        if crate::hwrt::rt_shadow_fix() && crate::hwrt::active() {
            self.fresh_tables.clear();
        } else {
            // Even with RT off, a list cut starts a new `HostList` after a
            // memory-value wait: CBV-bearing `fresh_tables` point to pre-wait
            // constant snapshots on the previous list and must be re-snapshotted.
            self.fresh_tables.retain(|_, v| !v.has_cbv);
        }
        if let Some(fast) = &mut self.fast {
            fast.clear_fresh_mru();
        }
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.host_list = (0, 0);
        self.root_args.clear();
        self.compute_root_args.clear();
        self.host_dyn.clear();
        if let Some(fast) = &mut self.fast {
            fast.invalidate_host_list_state();
        }
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            let vps = std::mem::take(&mut self.viewports);
            self.set_viewports(list, &vps);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            self.set_blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            self.set_stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    #[inline]
    fn root_table(&self, compute: bool, slot: u8) -> Option<u64> {
        if crate::pm4_fast::on() {
            return self.fast.as_deref().and_then(|f| f.bank(compute).table(slot));
        }
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(handle)) => Some(handle),
            _ => None,
        }
    }

    #[inline]
    fn root_view_addr(&self, compute: bool, slot: u8) -> Option<u64> {
        if crate::pm4_fast::on() {
            return self.fast.as_deref().and_then(|f| f.bank(compute).view(slot));
        }
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::View(address)) => Some(address),
            _ => None,
        }
    }

    #[inline]
    fn root_constants(&self, compute: bool, slot: u8) -> Option<&[u32]> {
        if crate::pm4_fast::on() {
            return self
                .fast
                .as_deref()
                .and_then(|f| f.bank(compute).constants(slot));
        }
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(Root::Constants(c)) => Some(c.as_slice()),
            _ => None,
        }
    }

    #[inline]
    fn user_value_with_heaps(
        &self,
        heaps: &BoundHeaps,
        compute: bool,
        slot: u8,
        root: RootType,
        dword: u32,
    ) -> u32 {
        match root {
            RootType::Table => match self.fast.as_deref().and_then(|f| f.bank(compute).table(slot)) {
                Some(handle) => match heaps.heap_of(handle) {
                    Some(heap) => (handle - heap.start) as u32,
                    None => {
                        once!(
                            handle = format_args!("{handle:#x}"),
                            "descriptor table outside the bound heaps"
                        );
                        0
                    }
                },
                None => {
                    once!(slot, ?root, "a shader reads a root argument the title did not set");
                    0
                }
            },
            RootType::Constants => match self
                .fast
                .as_deref()
                .and_then(|f| f.bank(compute).const_dword(slot, dword))
            {
                Some(v) => v,
                None => {
                    once!(slot, ?root, "a shader reads a root argument the title did not set");
                    0
                }
            },
            RootType::Other(_) => 0,
            _ => {
                once!(slot, ?root, "a shader reads a root argument the title did not set");
                0
            }
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        if crate::pm4_fast::on() {
            let heaps = BoundHeaps::resolve(self.heaps);
            return self.user_value_with_heaps(&heaps, compute, slot, root, dword);
        }
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.root_view_addr(compute, slot) {
                Some(address) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(address) => (address >> 32) as u32,
                None => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.root_view_addr(compute, slot) {
                Some(address) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                None => 0,
            };
        }
        if kind == victory_shader::emit::USER_VIEW_MARK || kind == victory_shader::emit::USER_VIEW_MARK + 1 {
            // The mark entry of the view found for the root UAV before the
            // user data (raw: elements of a byte).
            let entry = self.root_bounds.iter().find(|(s, _)| *s == slot).map_or(
                victory_shader::emit::MARK_SINK_ENTRY,
                |(_, b)| crate::write_marks::mark_entry(b.shadow.as_deref(), b.view_gpu, 1),
            );
            return entry[(kind - victory_shader::emit::USER_VIEW_MARK) as usize];
        }
        if kind == victory_shader::emit::USER_MARK_VIEWS_LAST {
            // As bound at `t<SLOT_MARK_VIEWS>` ([`State::mark_views`]).
            return self.mark_views().map_or(0, crate::write_marks::MarkViews::last);
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = self
                    .root_table(compute, slot)
                    .and_then(|table| crate::descriptor::view(table + u64::from(dword) * 4));
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.root_table(compute, slot) {
            Some(table) => crate::descriptor::view_held(table + u64::from(dword) * 4)
                .and_then(|(view, _refs)| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            None => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses: Few<u64, 16> = Few::default();
        let mut constants: Few<u32, 32> = Few::default();
        // (What it may write: its root views of unordered access.)
        let mut written: Few<u64, 8> = Few::default();
        for u in &t.used {
            if u.kind == ResourceType::Uav
                && u.root == RootType::Descriptor
                && let Some(address) = self.root_view_addr(compute, u.slot)
            {
                written.push(address);
            }
        }
        if crate::pm4_fast::on() {
            if let Some(fast) = self.fast.as_deref() {
                fast.bank(compute).for_each_active(|_, entry| match entry {
                    crate::pm4_fast::ActiveRoot::View(address) if use_ != crate::memory::Use::Reads => {
                        addresses.push(address);
                    }
                    crate::pm4_fast::ActiveRoot::Constants(values) => {
                        for &v in values {
                            constants.push(v);
                        }
                    }
                    _ => {}
                });
            }
        } else {
            for root in self.roots_ref(compute) {
                match root {
                    // (Of a program that only walks structures, the structures'
                    // views below: its root views are constants and tables.)
                    Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                    Root::Constants(values) => {
                        for &v in values {
                            constants.push(v);
                        }
                    }
                    _ => {}
                }
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The draw that makes a mirror view's material mask reads the view's
    /// colour: the 2D texture of 8 bits a channel among its tables' views.
    fn mirror_colour(&self, p: &HostPipeline) {
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
                let Some(table) = self.root_table(false, u.slot) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                let View::Shader(resource, _) = view else {
                    continue;
                };
                let Some(texture) = crate::resource::host_resource(resource as This) else {
                    continue;
                };
                // SAFETY: a live resource.
                let d = unsafe { texture.GetDesc() };
                if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && matches!(d.Format.0, 27..=29) {
                    crate::mirror::note_colour(resource);
                    return;
                }
            }
        }
    }

    /// Before the sky is drawn into a mirror view's lit image (this draw's
    /// first target): the light around, added there within the draw's
    /// scissor. True if the pass was recorded (it leaves its own state on
    /// the host list). Uses `SHADER_RESOURCE` (`0xC0`, Darner `draw.rs:2824`)
    /// so compute/pixel readers do not hit D3D12 debug message 538.
    fn mirror_light(&self, list: &HostList) -> bool {
        const RENDER_TARGET: u32 = 0x4;
        const SHADER_RESOURCE: u32 = 0xC0;
        let (Some(&lit), Some(colour)) = (self.targets.first(), crate::mirror::colour()) else {
            return false;
        };
        if crate::mirror::level() == 0.0 || colour == lit {
            return false;
        }
        let rect = match (self.scissors.first(), self.viewports.first()) {
            (Some(rect), _) => *rect,
            (None, Some(v)) => RECT {
                left: v.TopLeftX as i32,
                top: v.TopLeftY as i32,
                right: (v.TopLeftX + v.Width) as i32,
                bottom: (v.TopLeftY + v.Height) as i32,
            },
            (None, None) => return false,
        };
        crate::list::ensure_state(list, lit as This, RENDER_TARGET);
        crate::list::ensure_state(list, colour as This, SHADER_RESOURCE);
        crate::mirror::light(list, lit as This, colour as This, rect)
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.prepare_for_pipeline(list, p, indexed, mesh)
    }

    fn prepare_for_pipeline(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        mesh: bool,
    ) -> bool {
        let pm4_fast = crate::pm4_fast::on();
        if pm4_fast
            || should_follow_host_list(
                crate::root_args::gfx_skip_on(),
                crate::hwrt::requested(),
                crate::flicker_diag::state_sync_fix(),
            )
        {
            self.follow_host_list(list);
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        // Opt-in mirror ambient lighting (`VICTORY_MIRROR_AMBIENT`; off by default).
        if !mesh
            && crate::mirror::level() > 0.0
            && let Some(part) = p.stages.iter().find_map(|s| s.shader.mirror)
        {
            match part {
                crate::mirror::Part::Mask => self.mirror_colour(p),
                crate::mirror::Part::Sky => {
                    if self.mirror_light(list) {
                        self.replay(list);
                        self.state_sync.invalidate();
                    }
                }
            }
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        if pm4_fast {
            let epoch = list.epoch();
            if p.slots != 0 {
                let need_mask = {
                    let f = self.fast_mut();
                    if f.vb_epoch != epoch {
                        f.vb_epoch = epoch;
                        f.vb_refreshed_mask = 0;
                        p.slots
                    } else {
                        p.slots & (!(f.vb_refreshed_mask & f.vb_bound_mask) | f.vb_dirty)
                    }
                };
                if need_mask != 0 {
                    let mut emit_mask = 0u32;
                    let mut m = need_mask;
                    while m != 0 {
                        let slot = m.trailing_zeros() as usize;
                        let bit = 1u32 << slot;
                        m &= m - 1;
                        let v = self.vertex[slot];
                        let (new_view, resolved) = if v.address == 0 || v.size == 0 {
                            (D3D12_VERTEX_BUFFER_VIEW::default(), true)
                        } else if let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) {
                            shadow.refresh(list, v.address, u64::from(v.size));
                            (
                                D3D12_VERTEX_BUFFER_VIEW {
                                    BufferLocation: shadow.gpu(v.address),
                                    SizeInBytes: v
                                        .size
                                        .min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                                    StrideInBytes: v.stride,
                                },
                                true,
                            )
                        } else {
                            (D3D12_VERTEX_BUFFER_VIEW::default(), false)
                        };
                        let f = self.fast_mut();
                        if (f.vb_bound_mask & bit) == 0 || !crate::pm4_fast::vb_view_eq(f.vb_views[slot], new_view) {
                            f.vb_views[slot] = new_view;
                            emit_mask |= bit;
                        }
                        f.vb_bound_mask |= bit;
                        if resolved {
                            f.vb_refreshed_mask |= bit;
                            f.vb_dirty &= !bit;
                        } else {
                            f.vb_refreshed_mask &= !bit;
                        }
                    }
                    if emit_mask != 0 {
                        let views = &self.fast.as_deref().unwrap().vb_views;
                        crate::pm4_fast::for_each_contiguous_run(emit_mask, |start, end| {
                            // SAFETY: an open list; the views name live host buffers.
                            unsafe { l.IASetVertexBuffers(start as u32, Some(&views[start..end])) };
                        });
                    }
                }
            }
            if indexed {
                let skip_ib = {
                    let f = self.fast_mut();
                    !f.ib_dirty && f.ib_refreshed && f.ib_bound && f.ib_epoch == epoch
                };
                if !skip_ib {
                    let v = self.index;
                    let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                        return false;
                    };
                    shadow.refresh(list, v.address, u64::from(v.size));
                    let view = D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: v
                            .size
                            .min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                        Format: DXGI_FORMAT(v.format as i32),
                    };
                    let f = self.fast_mut();
                    if !f.ib_bound || !crate::pm4_fast::ib_view_eq(f.ib_view, view) {
                        // SAFETY: an open list; the view names a live host buffer.
                        unsafe { l.IASetIndexBuffer(Some(&view)) };
                        f.ib_view = view;
                        f.ib_bound = true;
                    }
                    f.ib_dirty = false;
                    f.ib_refreshed = true;
                    f.ib_epoch = epoch;
                }
            }
        } else {
            // Vertex buffers the input layout reads.
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if p.slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    StrideInBytes: v.stride,
                };
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0
                    && (!crate::root_args::state_dedup_on() || self.host_dyn.vertex_buffers(&views[..count]))
                {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if indexed {
                let v = self.index;
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    return false;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    Format: DXGI_FORMAT(v.format as i32),
                };
                if !crate::root_args::state_dedup_on() || self.host_dyn.index_buffer(view) {
                    // SAFETY: an open list; the view names a live host buffer.
                    unsafe { l.IASetIndexBuffer(Some(&view)) };
                }
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        let sync_fix = crate::flicker_diag::state_sync_fix();
        let sync_diag = crate::flicker_diag::on();
        let list_ptr = std::ptr::from_ref(list) as usize;
        let epoch = if sync_fix || sync_diag { list.state_epoch() } else { 0 };
        let mut synced_targets_now = false;
        let mut synced_depth_now = false;
        if sync_diag
            && self.state_sync.targets_synced
            && (self.state_sync.list_ptr != list_ptr || self.state_sync.targets_epoch != epoch)
        {
            for &t in &self.targets {
                if list.tracked_state(t as This).is_some_and(|cur| cur != RENDER_TARGET) {
                    crate::flicker_diag::note_stale_rt();
                }
            }
            if !sync_fix {
                self.state_sync.mark_targets_synced(list_ptr, epoch);
            }
        }
        if self.state_sync.needs_targets_sync(list_ptr, epoch, sync_fix) {
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            synced_targets_now = true;
        }
        let mut depth_state_now = 0u32;
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            let is_twin = list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            let dsv_epoch = if sync_fix || sync_diag { list.state_epoch() } else { 0 };
            if sync_diag
                && state == self.state_sync.last_depth_state
                && (self.state_sync.list_ptr != list_ptr || self.state_sync.depth_epoch != dsv_epoch)
            {
                if list.tracked_state(self.depth as This).is_some_and(|cur| cur != state) {
                    crate::flicker_diag::note_stale_dsv();
                }
                if !sync_fix {
                    self.state_sync.mark_depth_synced(list_ptr, dsv_epoch, state);
                }
            }
            // `HostList::settle` inside `twin_use` -> `twin_copy` transitions a
            // depth twin to `COPY_DEST`/`COPY_SOURCE` without bumping
            // `state_epoch`. Force a DSV barrier whenever a depth twin's tracked
            // state moved away from `state` so `VICTORY_STATE_SYNC_FIX` never
            // draws onto a depth texture still in a copy state.
            if is_twin
                && sync_fix
                && list.tracked_state(self.depth as This).is_some_and(|cur| cur != state)
            {
                self.state_sync.last_depth_state = 0;
                if let Some(fast) = &mut self.fast {
                    fast.depth_sync_epoch = 0;
                }
            }
            if self.state_sync.needs_depth_sync(list_ptr, dsv_epoch, state, sync_fix) {
                crate::list::ensure_state(list, self.depth as This, state);
                depth_state_now = state;
                synced_depth_now = true;
            }
        }
        if synced_targets_now || synced_depth_now {
            let post_epoch = if sync_fix || sync_diag { list.state_epoch() } else { 0 };
            if synced_targets_now {
                self.state_sync.mark_targets_synced(list_ptr, post_epoch);
            }
            if synced_depth_now {
                self.state_sync.mark_depth_synced(list_ptr, post_epoch, depth_state_now);
            }
            if pm4_fast {
                let ep = list.epoch();
                let f = self.fast_mut();
                if synced_targets_now {
                    f.targets_sync_epoch = ep;
                }
                if synced_depth_now {
                    f.depth_sync_epoch = ep;
                }
            }
        }
        true
    }

    /// Clears the tracking of what the host list has bound (`host_roots`,
    /// `host_pipeline`, `host_heaps`, `root_args`) when `list` is another host
    /// list, or the same one in a new recording ([`HostList::recording_epoch`]
    /// changed): that recording has none of it bound. Draws and mesh
    /// dispatches come through [`State::prepare_for`], dispatches straight to
    /// [`State::bind`]; both call this when `VICTORY_ROOT_ARG_SKIP=1`
    /// (ported from Darner `585394a`, `infamous20x`).
    fn follow_host_list(&mut self, list: &HostList) {
        self.follow_host_list_key((std::ptr::from_ref(list) as usize, list.recording_epoch()));
    }

    fn follow_host_list_key(&mut self, list_now: (usize, u64)) {
        if self.host_list != list_now {
            self.host_list = list_now;
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = [0; 2];
            self.host_heaps_set = false;
            self.root_args.clear();
            self.compute_root_args.clear();
            self.host_dyn.clear();
            if let Some(fast) = &mut self.fast {
                fast.invalidate_host_list_state();
            }
        }
    }

    fn clear_for_heap_change(&mut self) {
        self.host_heaps = self.heaps;
        self.host_heaps_set = true;
        self.host_roots = [0; 2];
        self.root_args.clear();
        self.compute_root_args.clear();
        if let Some(fast) = &mut self.fast {
            fast.clear_root_args();
        }
    }

    fn note_root_signature_set(&mut self, compute: bool, root: usize) {
        if compute {
            self.compute_root_args.clear();
        } else {
            // Every graphics root argument is undefined after SetGraphicsRootSignature.
            self.root_args.clear();
            if let Some(fast) = &mut self.fast {
                fast.clear_root_args();
            }
        }
        self.host_roots[usize::from(compute)] = root;
    }

    /// Clears host-side compute pipeline/root tracking after an internal compute
    /// helper (indirect clamp, ambient pass) ran on the host list; graphics root
    /// arguments and dynamic IA/RS/OM state are untouched by compute passes.
    fn invalidate_compute_host(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.compute_root_args.clear();
        if let Some(fast) = &mut self.fast {
            fast.last_gfx_pso = 0;
        }
    }

    /// Binds `self.heaps` onto `list` if not already bound (pure no-op when
    /// `self.host_heaps_set && self.host_heaps == self.heaps`, avoiding any
    /// `SetDescriptorHeaps` GPU Wait-For-Idle pipeline drain).
    fn ensure_heaps(&mut self, list: &HostList) {
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut heap_count = 0usize;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[heap_count] = Some(h);
                heap_count += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[heap_count] = Some(h);
                heap_count += 1;
            }
            if heap_count > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { list.list.SetDescriptorHeaps(&heaps[..heap_count]) };
            }
            self.clear_for_heap_change();
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        if crate::pm4_fast::on() {
            return self.bind_fast(list, p, compute);
        }
        if should_follow_host_list(
            crate::root_args::gfx_skip_on(),
            crate::hwrt::requested(),
            crate::flicker_diag::state_sync_fix(),
        ) {
            // Dispatches come here without `prepare_for`: clear host tracking
            // if this is another host list or a new recording (`585394a`).
            self.follow_host_list(list);
        }
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        self.ensure_heaps(list);
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        if !compute && crate::root_args::gfx_skip_on() {
            crate::root_args::report();
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.note_root_signature_set(compute, root);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            if self.batch.as_ref().is_some_and(|b| b.keep.is_some())
                && (stage.shader.ambient.is_some() || crate::pipeline::is_builder(self.pipeline as This)
                    || t.stores && (t.stores_by_address
                        || t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
                        || stage.root_uavs.is_empty() || !crate::pipeline::host::bounded_root_srvs()
                        || !stage.shader.root_writers_only()))
            {
                self.clear_batch();
            }
            STORES.set(t.stores);
            MARKED.set(marks_declared(p.marks_complete, self.mark_views()));
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            MARKED.set(false);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // Write marks: the views of the root UAVs, found once before the
            // user data asks for their marks and bound from the same
            // (a shader that asks for none has them found where they are bound).
            self.root_bounds.clear();
            let early = t.host.user_data.iter().any(|u| {
                matches!(u.root, RootType::Other(k) if k == victory_shader::emit::USER_VIEW_MARK || k == victory_shader::emit::USER_VIEW_MARK + 1)
            });
            if early && !self.resolve_root_bounds(list, &stage.root_uavs, compute, writes, p.marks_complete) {
                return false;
            }
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // (`VICTORY_ROOT_ARG_SKIP=1` / `VICTORY_STATE_DEDUP=1`: skip
                // redundant graphics root constants; compute root constants
                // change on 99.2% of dispatches, so skip tracking them while
                // keeping compute root-view dedup which hits 91.3%.)
                let skip = if compute {
                    false
                } else {
                    crate::root_args::gfx_skip_on() && !self.root_args.constants(param, values)
                };
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if !skip {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            let vehicle_stage = !compute
                && matches!(stage.shader.stage, "vertex" | "mesh" | "amplification" | "hull" | "domain");
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        // (The directory lives as long as the process and
                        // the list holds it.)
                        if let Some(m) = &memory {
                            self.root_arg(l, compute, param, crate::root_args::Kind::Srv, m.directory);
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // (The table lives as long as the heap the list
                            // holds.)
                            Some(gpu) => self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu),
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_MARK_VIEWS {
                        // Ours: the mark entries of the view heap's slots
                        // (none: the sink's alone, `USER_MARK_VIEWS_LAST` 0).
                        let gpu = match self.mark_views() {
                            Some(table) => {
                                if list.first_use(table.gpu() as usize | 4) {
                                    list.keep(table.buffer());
                                }
                                table.gpu()
                            }
                            None => crate::write_marks::sink_views_gpu(),
                        };
                        if gpu == 0 {
                            once!("a shader with write marks and no table of them: the draw is dropped");
                            crate::write_marks::MARKS_DROPPED.fetch_add(1, Ordering::Relaxed);
                            return false;
                        }
                        // (The table lives as long as the heap the list holds,
                        // or the sink's for the process.)
                        self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu);
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        match self.heap_strides(list) {
                            // (The table lives as long as the heap the list
                            // holds.)
                            Some(gpu) => self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu),
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    if srv
                        && (victory_shader::emit::SLOT_TLAS_BASE..=victory_shader::emit::SLOT_TLAS_MAX)
                            .contains(&slot)
                    {
                        // Hardware ray tracing (`VICTORY_HW_RT=1`): bind the host DXR 1.1 TLAS
                        // built for the console structure named in the title's descriptor table.
                        let console_va = t
                            .host
                            .ray_queries
                            .tlas_srvs
                            .iter()
                            .find(|&&(s, _, _)| s == slot)
                            .map_or(0, |&(_, table, dword)| self.view_address(compute, table, dword));
                        let gpu = crate::hwrt::tlas_gpu_va(list, console_va);
                        if gpu == 0 {
                            once!(slot, "a ray query without hardware ray tracing on: the dispatch is dropped");
                            return false;
                        }
                        self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu);
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased, vehicle_stage) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv, vehicle_stage) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // (The address is in live memory.)
                    let kind = if srv { crate::root_args::Kind::Srv } else { crate::root_args::Kind::Cbv };
                    self.root_arg(l, compute, param, kind, gpu);
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_MEET {
                    if let Some(gpu) = crate::host::bind_defrag_counter(&list.list) {
                        // SAFETY: an open list; the buffer lives for the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    // (The buffer lives as long as the process and the list
                    // holds it.)
                    if let Some(m) = &memory {
                        self.root_arg(l, compute, param, crate::root_args::Kind::Uav, m.faults);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_SAMPLED {
                    // Ours: where shaders mark the texture slots they read.
                    // (The buffer lives as long as the process.)
                    if let Some(gpu) = crate::sampled::gpu() {
                        self.root_arg(l, compute, param, crate::root_args::Kind::Uav, gpu);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_WRITTEN {
                    // Ours: the MARKS buffer of write marks.
                    let gpu = crate::write_marks::marks_gpu();
                    if gpu == 0 {
                        once!("a shader with write marks and no MARKS buffer: the draw is dropped");
                        crate::write_marks::MARKS_DROPPED.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    // (The buffer lives as long as the process.)
                    self.root_arg(l, compute, param, crate::root_args::Kind::Uav, gpu);
                    continue;
                }
                let bound = match self.root_bounds.iter().find(|(s, _)| *s == slot) {
                    Some((_, bound)) => Some(bound.clone()),
                    None => self.root_bound(list, slot, compute, writes, p.marks_complete),
                };
                let Some(bound) = bound else {
                    return false;
                };
                if !self.bind_root_uav(list, &bound, param, compute) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// `VICTORY_PM4_FAST=1` hot-path implementation of [`State::bind`]:
    /// uses precomputed pipeline/stage masks, `BoundHeaps`, `u64` dirty-bitmask
    /// whole-stage `user_data` skip, O(1) `FastRootArgs`, cached `first_use` /
    /// `bind_pipeline` / root-CBV / root-SRV guards, and conditional `twins_written`.
    fn bind_fast(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.follow_host_list(list);
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        if self.heaps[0] == 0
            && p.meta.needs_view_heap
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut heap_count = 0usize;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[heap_count] = Some(h);
                heap_count += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[heap_count] = Some(h);
                heap_count += 1;
            }
            if heap_count > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..heap_count]) };
            }
            self.clear_for_heap_change();
        }
        let heaps = BoundHeaps::resolve(self.heaps);
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root_args_on = crate::root_args::gfx_skip_on();
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.note_root_signature_set(compute, root);
        }
        let pso_raw = p.pso.as_raw() as usize;
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = pso_raw;
            if self.fast_mut().note_bound_pso(pso_raw) {
                list.bind_pipeline(&p.name, &p.pso, &p.root);
            }
        }
        let cur_heaps = self.heaps;
        let same_gfx_pso = !compute
            && root_args_on
            && {
                let f = self.fast_mut();
                f.last_gfx_pso == pso_raw && f.last_gfx_heaps == cur_heaps
            };
        let mark_views = p.marks_complete.then(|| heaps.mark_views()).flatten();
        let marked_flag = p.marks_complete && mark_views.is_some();
        let is_builder = crate::pipeline::is_builder(self.pipeline as This);
        let bounded_srvs = crate::pipeline::host::bounded_root_srvs();
        let builder_quarantined = is_builder && crate::pipeline::builder_quarantined(self.pipeline as This);
        let write_skip_on = write_skip();
        let picked_on = crate::picked::on();

        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            if self.batch.as_ref().is_some_and(|b| b.keep.is_some())
                && (stage.shader.ambient.is_some()
                    || is_builder
                    || t.stores
                        && (t.stores_by_address
                            || stage.has_slot_memory
                            || stage.root_uavs.is_empty()
                            || !bounded_srvs
                            || !stage.shader.root_writers_only()))
            {
                self.clear_batch();
            }
            let made = if stage.has_tables {
                STORES.set(t.stores);
                MARKED.set(marked_flag);
                if t.stores && picked_on && crate::picked::picks(&stage.shader, &t.picks) {
                    crate::picked::runs_in(list);
                }
                let made = self.tables_with_heaps(list, &t.tables, compute, &heaps);
                STORES.set(true);
                MARKED.set(false);
                made
            } else {
                if t.stores && picked_on && crate::picked::picks(&stage.shader, &t.picks) {
                    crate::picked::runs_in(list);
                }
                Few::default()
            };
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                if !compute {
                    self.fast_mut().last_gfx_pso = 0;
                }
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            let writes = (t.stores || !write_skip_on) && !builder_quarantined;
            let memory = if stage.has_slot_memory {
                let use_ = if is_builder || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    if !compute {
                        self.fast_mut().last_gfx_pso = 0;
                    }
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            self.root_bounds.clear();
            if stage.has_early_view_mark
                && !self.resolve_root_bounds(list, &stage.root_uavs, compute, writes, p.marks_complete)
            {
                if !compute {
                    self.fast_mut().last_gfx_pso = 0;
                }
                return false;
            }
            if let Some((param, dwords)) = stage.user_data {
                let fast_skip_user = same_gfx_pso
                    && !stage.user_has_other
                    && !stage.user_has_high_slot
                    && {
                        let f = self.fast_mut();
                        (f.gfx.dirty_consts & stage.user_const_mask) == 0
                            && (f.gfx.dirty_tables & stage.user_table_mask) == 0
                            && f.same_stage_made(stage_idx, &made)
                            && f.root_args.has_inline_constants(param, dwords)
                    };
                if fast_skip_user {
                    self.fast_mut().root_args.note_constants_skipped();
                    #[cfg(feature = "diagnostics")]
                    if let Some(held) = self.fast.as_deref().and_then(|f| f.root_args.held_constants(param)) {
                        self.user.clear();
                        self.user.extend_from_slice(held);
                    }
                } else {
                    let mut room = [0u32; 64];
                    let mut more = Vec::new();
                    let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                        Some(values) => values,
                        None => {
                            more.resize(dwords as usize, 0);
                            &mut more
                        }
                    };
                    let has_made = !made.is_empty();
                    for u in &t.host.user_data {
                        values[u.index as usize] = match u.root {
                            RootType::Other(kind) => {
                                self.host_word(compute, kind, u.slot, u.dword, memory.as_ref())
                            }
                            RootType::Table if has_made => {
                                match made.iter().find(|m| m.0 == u.slot) {
                                    Some(&(_, offset)) => offset,
                                    None => self.user_value_with_heaps(
                                        &heaps,
                                        compute,
                                        u.slot,
                                        RootType::Table,
                                        u.dword,
                                    ),
                                }
                            }
                            _ => self.user_value_with_heaps(&heaps, compute, u.slot, u.root, u.dword),
                        };
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        self.user.clear();
                        self.user.extend_from_slice(values);
                    }
                    let skip = !compute && root_args_on && !self.fast_mut().root_args.constants(param, values);
                    if !compute {
                        self.fast_mut().record_stage_made(stage_idx, &made);
                    }
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else if !skip {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_cbvs {
                let Some(address) = self.root_view_addr(compute, slot) else {
                    once!(slot, "a shader reads a root view the title did not set");
                    continue;
                };
                let epoch = list.epoch();
                let gpu = if let Some(cached) = self.fast_mut().lookup_root_cbv(epoch, address) {
                    cached
                } else {
                    let Some((gpu, cacheable)) = root_view_ex(list, address, false, false) else {
                        continue;
                    };
                    if cacheable {
                        self.fast_mut().store_root_cbv(epoch, address, gpu);
                    }
                    gpu
                };
                self.root_arg(l, compute, param, crate::root_args::Kind::Cbv, gpu);
            }
            for &(slot, param) in &stage.root_srvs {
                if slot == victory_shader::emit::SLOT_MEMORY {
                    if let Some(m) = &memory {
                        self.root_arg(l, compute, param, crate::root_args::Kind::Srv, m.directory);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_STRIDES {
                    let view_heap_key = self.heaps[0];
                    let cached = {
                        let f = self.fast_mut();
                        (view_heap_key != 0
                            && f.host_heap_buffers_heap == view_heap_key
                            && f.host_heap_buffers_gpu != 0)
                            .then_some(f.host_heap_buffers_gpu)
                    };
                    let gpu = match cached {
                        Some(gpu) => Some(gpu),
                        None => {
                            let gpu = self.heap_buffers(list);
                            if let Some(gpu) = gpu
                                && view_heap_key != 0
                            {
                                let f = self.fast_mut();
                                f.host_heap_buffers_heap = view_heap_key;
                                f.host_heap_buffers_gpu = gpu;
                            }
                            gpu
                        }
                    };
                    match gpu {
                        Some(gpu) => self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu),
                        None => once!("a shader picks buffers from a view heap that is not set"),
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_MARK_VIEWS {
                    let view_heap_key = self.heaps[0];
                    let cached = {
                        let f = self.fast_mut();
                        (view_heap_key != 0
                            && f.host_mark_views_heap == view_heap_key
                            && f.host_mark_views_gpu != 0)
                            .then_some(f.host_mark_views_gpu)
                    };
                    let gpu = match cached {
                        Some(gpu) => gpu,
                        None => match heaps.mark_views() {
                            Some(table) => {
                                let g = table.gpu();
                                if list.first_use(g as usize | 4) {
                                    list.keep(table.buffer());
                                }
                                if g != 0 && view_heap_key != 0 {
                                    let f = self.fast_mut();
                                    f.host_mark_views_heap = view_heap_key;
                                    f.host_mark_views_gpu = g;
                                }
                                g
                            }
                            None => crate::write_marks::sink_views_gpu(),
                        },
                    };
                    if gpu == 0 {
                        once!("a shader with write marks and no table of them: the draw is dropped");
                        crate::write_marks::MARKS_DROPPED.fetch_add(1, Ordering::Relaxed);
                        if !compute {
                            self.fast_mut().last_gfx_pso = 0;
                        }
                        return false;
                    }
                    self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu);
                    continue;
                }
                if slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                    let view_heap_key = self.heaps[0];
                    let cached = {
                        let f = self.fast_mut();
                        (view_heap_key != 0
                            && f.host_heap_strides_heap == view_heap_key
                            && f.host_heap_strides_gpu != 0)
                            .then_some(f.host_heap_strides_gpu)
                    };
                    let gpu = match cached {
                        Some(gpu) => Some(gpu),
                        None => {
                            let gpu = self.heap_strides(list);
                            if let Some(gpu) = gpu
                                && view_heap_key != 0
                            {
                                let f = self.fast_mut();
                                f.host_heap_strides_heap = view_heap_key;
                                f.host_heap_strides_gpu = gpu;
                            }
                            gpu
                        }
                    };
                    match gpu {
                        Some(gpu) => self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu),
                        None => once!("a shader inspects table view kinds without a view heap set"),
                    }
                    continue;
                }
                if (victory_shader::emit::SLOT_TLAS_BASE..=victory_shader::emit::SLOT_TLAS_MAX)
                    .contains(&slot)
                {
                    // Hardware ray tracing (`VICTORY_HW_RT=1`): bind the host DXR 1.1 TLAS
                    // built for the console structure named in the title's descriptor table.
                    let console_va = t
                        .host
                        .ray_queries
                        .tlas_srvs
                        .iter()
                        .find(|&&(s, _, _)| s == slot)
                        .map_or(0, |&(_, table, dword)| self.view_address(compute, table, dword));
                    let gpu = crate::hwrt::tlas_gpu_va(list, console_va);
                    if gpu == 0 {
                        once!(slot, "a ray query without hardware ray tracing on: the dispatch is dropped");
                        if !compute {
                            self.fast_mut().last_gfx_pso = 0;
                        }
                        return false;
                    }
                    self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu);
                    continue;
                }
                let vehicle_stage = !compute
                && matches!(stage.shader.stage, "vertex" | "mesh" | "amplification" | "hull" | "domain");
                let Some(address) = self.root_view_addr(compute, slot) else {
                    once!(slot, "a shader reads a root view the title did not set");
                    if bounded_srvs && !self.root_srv_table(list, None, param, compute, false, false) {
                        if !compute {
                            self.fast_mut().last_gfx_pso = 0;
                        }
                        return false;
                    }
                    continue;
                };
                let biased = stage.is_biased_srv(slot);
                if bounded_srvs {
                    if !self.root_srv_table(list, Some(address), param, compute, biased, vehicle_stage) {
                        if !compute {
                            self.fast_mut().last_gfx_pso = 0;
                        }
                        return false;
                    }
                    continue;
                }
                let Some(mut gpu) = root_view(list, address, true, vehicle_stage) else {
                    continue;
                };
                if biased {
                    gpu -= u64::from(self.host_word(
                        compute,
                        victory_shader::emit::USER_VIEW_BIAS,
                        slot,
                        0,
                        None,
                    ));
                }
                self.root_arg(l, compute, param, crate::root_args::Kind::Srv, gpu);
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_MEET {
                    if let Some(gpu) = crate::host::bind_defrag_counter(&list.list)
                        && compute
                    {
                        self.root_arg(l, true, param, crate::root_args::Kind::Uav, gpu);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    if let Some(m) = &memory {
                        self.root_arg(l, compute, param, crate::root_args::Kind::Uav, m.faults);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_SAMPLED {
                    if let Some(gpu) = crate::sampled::gpu() {
                        self.root_arg(l, compute, param, crate::root_args::Kind::Uav, gpu);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_WRITTEN {
                    let gpu = crate::write_marks::marks_gpu();
                    if gpu == 0 {
                        once!("a shader with write marks and no MARKS buffer: the draw is dropped");
                        crate::write_marks::MARKS_DROPPED.fetch_add(1, Ordering::Relaxed);
                        if !compute {
                            self.fast_mut().last_gfx_pso = 0;
                        }
                        return false;
                    }
                    self.root_arg(l, compute, param, crate::root_args::Kind::Uav, gpu);
                    continue;
                }
                let bound = match self.root_bounds.iter().find(|(s, _)| *s == slot) {
                    Some((_, bound)) => Some(bound.clone()),
                    None => self.root_bound(list, slot, compute, writes, p.marks_complete),
                };
                let Some(bound) = bound else {
                    if !compute {
                        self.fast_mut().last_gfx_pso = 0;
                    }
                    return false;
                };
                if !self.bind_root_uav(list, &bound, param, compute) {
                    if !compute {
                        self.fast_mut().last_gfx_pso = 0;
                    }
                    return false;
                }
            }
        }
        if !compute {
            let cur_heaps = self.heaps;
            let f = self.fast_mut();
            f.last_gfx_pso = pso_raw;
            f.last_gfx_heaps = cur_heaps;
            f.gfx.dirty_consts &= !p.meta.all_user_const_mask;
            f.gfx.dirty_tables &= !p.meta.all_user_table_mask;
        }
        list.twins_written();
        true
    }

    /// Sets a root view (or one-view table, `value` its descriptor handle)
    /// at `param`: compute's always, graphics' unless the host list holds
    /// that very one there already (`VICTORY_ROOT_ARG_SKIP=1`,
    /// [`crate::root_args`]).
    fn root_arg(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, kind: crate::root_args::Kind, value: u64) {
        use crate::root_args::Kind;
        if compute {
            if crate::root_args::state_dedup_on()
                && !self.compute_root_args.view_tracked(param, kind, value, true)
            {
                return;
            }
        } else if crate::root_args::gfx_skip_on() {
            let emit = if crate::pm4_fast::on() {
                self.fast_mut().root_args.view(param, kind, value)
            } else {
                self.root_args.view(param, kind, value)
            };
            if !emit {
                return;
            }
        }
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
        // SAFETY: an open list; the callers pass live views and handles in
        // the bound heap, as they did to the calls themselves.
        unsafe {
            match (compute, kind) {
                (false, Kind::Cbv) => l.SetGraphicsRootConstantBufferView(param, value),
                (false, Kind::Srv) => l.SetGraphicsRootShaderResourceView(param, value),
                (false, Kind::Uav) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (false, Kind::Table) => l.SetGraphicsRootDescriptorTable(param, table),
                (true, Kind::Cbv) => l.SetComputeRootConstantBufferView(param, value),
                (true, Kind::Srv) => l.SetComputeRootShaderResourceView(param, value),
                (true, Kind::Uav) => l.SetComputeRootUnorderedAccessView(param, value),
                (true, Kind::Table) => l.SetComputeRootDescriptorTable(param, table),
            }
        }
    }

    /// Write marks: the views of a stage's root UAVs (`root_uavs`, title
    /// parameter and ours), each found once ([`State::root_bound`]), into
    /// [`State::root_bounds`]. False if the draw must be dropped.
    fn resolve_root_bounds(&mut self, list: &HostList, root_uavs: &[(u8, u32)], compute: bool, writes: bool, marked: bool) -> bool {
        use victory_shader::emit::{SLOT_FAULTS, SLOT_MEET, SLOT_SAMPLED, SLOT_WRITTEN};
        for &(slot, _) in root_uavs {
            if [SLOT_MEET, SLOT_FAULTS, SLOT_SAMPLED, SLOT_WRITTEN].contains(&slot) {
                continue;
            }
            let Some(bound) = self.root_bound(list, slot, compute, writes, marked) else {
                return false;
            };
            self.root_bounds.push((slot, bound));
        }
        true
    }

    /// Finds the view a root UAV binds, at title root parameter `slot`: a
    /// raw unordered access view of the title buffer's host copy from the
    /// address the title set there on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run, `marked` if its
    /// pipeline's marks are complete and the copy has marks. `None` if the
    /// draw must be dropped. Bound by [`State::bind_root_uav`].
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_bound(
        &mut self,
        list: &HostList,
        slot: u8,
        compute: bool,
        writes: bool,
        marked: bool,
    ) -> Option<crate::write_marks::RootBound> {
        use crate::write_marks::RootBound;
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let address = match self.root_view_addr(compute, slot) {
            Some(address) => Some(address),
            None => {
                once!(slot, "a shader writes through a root view the title did not set");
                None
            }
        };
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        // Byte 0 of the view bound: from the 16 bytes below the address, the
        // shader adds the rest (`victory_shader::emit::USER_VIEW_BIAS`).
        let view_gpu = |a: u64, s: &crate::shadow::Shadow| {
            // SAFETY: a live buffer.
            crate::write_marks::root_view_gpu(unsafe { s.buffer.GetGPUVirtualAddress() }, s.gpu(a))
        };
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline;
        let mut ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            if let Some(keep) = self.batch.as_mut().and_then(|b| b.keep.as_mut()) {
                if s.in_place() {
                    // Other title addresses can map the same physical pages.
                    if let Some(mut batch) = self.batch.take()
                        && let Some(spare) = batch.table.take_fast()
                    {
                        self.batch_table_spare = Some(spare);
                    }
                } else {
                    // The actual raw UAV starts at a 16-byte boundary. Its
                    // minimum size is one dword, even for a shorter view.
                    let bias = s.offset(a) & 15;
                    keep.writes.note(a - bias, len.saturating_add(bias).max(4));
                }
            }
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline);
                s.shader_writes_marked(list, a, len, marked && s.mark_base().is_some());
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return None;
            };
            ready(a, &s);
            let view_gpu = view_gpu(a, &s);
            return Some(RootBound { shadow: Some(s), view_gpu, slot: None });
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return None;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        if let Some(&(index, ref shadow)) = self.root_uav_slots.get(&key) {
            let shadow = shadow.clone();
            let mut view = 0;
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                ready(a, s);
                view = view_gpu(a, s);
            }
            return Some(RootBound { shadow, view_gpu: view, slot: Some(index) });
        }
        let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
        let index = host.dynamic(1).or_else(|| {
            crate::host::settle_for_fence();
            host.dynamic(1)
        })?;
        self.dynamic.push((key.0, host.id(), index, 1));
        let mut view = 0;
        if let Some((a, s)) = &shadow {
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let offset = s.gpu(*a) - base;
            // Raw views start on 16 bytes: from the 16 bytes
            // below, and the shader adds the rest to its offsets
            // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
            // not on 16 bytes got a null view at first: the
            // builder's counters are at such addresses.)
            let bias = offset & 15;
            view = crate::write_marks::root_view_gpu(base, s.gpu(*a));
            let entry = crate::write_marks::mark_entry(Some(&**s), view, 1);
            host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias, entry);
            ready(*a, s);
        } else {
            host.null_raw_uav_at(index);
        }
        let shadow = shadow.map(|(_, s)| s);
        self.root_uav_slots.insert(key, (index, shadow.clone()));
        Some(RootBound { shadow, view_gpu: view, slot: Some(index) })
    }

    /// Binds the root UAV [`State::root_bound`] found at root parameter
    /// `param`: its list slot as a one-view table, or its view as a root
    /// descriptor. False (the draw must be dropped) if the view heap has gone
    /// meanwhile: the parameter is left unset.
    fn bind_root_uav(&mut self, list: &HostList, bound: &crate::write_marks::RootBound, param: u32, compute: bool) -> bool {
        let Some(index) = bound.slot else {
            // (The address is in a live buffer.)
            self.root_arg(&list.list, compute, param, crate::root_args::Kind::Uav, bound.view_gpu);
            return true;
        };
        let Some(host) = (match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }) else {
            once!("a root UAV whose view heap went: the draw is dropped");
            return false;
        };
        let handle = host.gpu_handle(index);
        // (The slot is in the bound view heap.)
        self.root_arg(&list.list, compute, param, crate::root_args::Kind::Table, handle.ptr);
        true
    }

    /// Write marks: the mark entries of the bound view heap's slots, if it
    /// has them (`t<SLOT_MARK_VIEWS>`, `USER_MARK_VIEWS_LAST`).
    fn mark_views(&self) -> Option<&'static crate::write_marks::MarkViews> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?
            .host()?
            .mark_views()
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
        vehicle_stage: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 62). When `VICTORY_VEHICLE_STREAM_SAFE=1`,
        // tag geometry-stage (`vertex`/`mesh`) root SRVs separately so an earlier
        // pixel/compute binding at the same address cannot clip a vertex block.
        let vehicle_bit = u64::from(vehicle_stage && crate::shadow::vehicle_stream_safe()) << 62;
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63 | vehicle_bit,
        );
        let pm4_fast = crate::pm4_fast::on();
        let epoch = if pm4_fast { list.epoch() } else { 0 };
        if pm4_fast
            && let Some(index) = self.fast_mut().lookup_root_srv_mru(epoch, key.0, key.1)
        {
            let handle = host.gpu_handle(index);
            self.root_arg(&list.list, compute, param, crate::root_args::Kind::Table, handle.ptr);
            return true;
        }
        let index = if let Some(&(index, ref shadow)) = self.root_srv_slots.get(&key) {
            // As for root descriptors (`root_view`): all that is left of the
            // buffer is brought up to date. The first 1 MiB only left what lay
            // past it stale (most mesh vertex streams reach further).
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                s.refresh(list, a, s.left(a));
            }
            if pm4_fast {
                self.fast_mut().store_root_srv_mru(epoch, key.0, key.1, index);
            }
            index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find_stream_for(a, vehicle_stage).map(|s| (a, s)));
            let Some(index) = host.dynamic(1).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            match &shadow {
                Some((a, s)) => {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at(index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    s.refresh(list, *a, s.left(*a));
                }
                None => host.null_raw_at(index),
            }
            self.root_srv_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            if pm4_fast {
                self.fast_mut().store_root_srv_mru(epoch, key.0, key.1, index);
            }
            index
        };
        let handle = host.gpu_handle(index);
        // (The slot is in the bound view heap.)
        self.root_arg(&list.list, compute, param, crate::root_args::Kind::Table, handle.ptr);
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let _ = self.heap_textures(list, heap, host, None);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`VICTORY_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`VICTORY_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            drain_pending_unclamp();
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some((view, _refs)) = crate::descriptor::view_held(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let Ok(texture) = crate::resource::host_resource_for_upload(resource) else {
                            host.restore_pending_list_flip(item);
                            continue;
                        };
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.stages.iter().any(|s| bake_shader(&s.shader)) {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// The title slots a draw of the title's bake can pick textures from.
    ///
    /// The bake programs (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`,
    /// from their native code) name no texture in a table: the skin's own
    /// texture is the heap slot at byte 0x20 of the constants at table 1,
    /// and each decoration's textures are slots named in its record of the
    /// structured buffer at table 1 (304 bytes a record), the records from
    /// the one the constants hold at 0x78 to the one at 0x7c. So: every
    /// word of the draw's constants (root and table) and of the records of
    /// its buffers that is the number of a slot holding a texture view. The
    /// records of a buffer are those the constants' words at 0x78 and 0x7c
    /// name when they make a range of a few records inside it; else its
    /// first 64 KiB. A word that is a slot number by chance costs one look
    /// at that texture's memory (and its upload if the card's copy is not
    /// what that memory holds).
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let entry = |slot: u8, dwords: u32| {
            let table = self.root_table(false, slot)?;
            crate::descriptor::view_held(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some((View::Constant(address, size), _)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(constants) = self.root_constants(false, u.slot) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((view, _refs)) = entry(u.slot, u.table_offset_dwords) else { continue };
                let Some((address, len)) = crate::descriptor::host::buffer_range(&view) else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        // (Not a null view: slot 1 and others hold views of no resource,
        // which small numbers among the words name all the time; they were
        // the "failed" sources of the first runs, 588 of 3,720.)
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view_held).as_ref().is_some_and(|(view, _)| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Before a draw of the title's bake: every slot it can pick a texture
    /// from ([`State::bake_sources`]) shows that texture as title memory
    /// holds it now, whatever the pass over the queue got to. That pass
    /// serves due slots newest write first within a budget, refuses new
    /// host copies while the card has no room (and holds such slots back
    /// for about four seconds), and does not look at a slot it served
    /// before unless something told of a change: a bake that ran with one
    /// of its sources missed baked that slot's stand-in (another texture of
    /// the same kind, `VICTORY_KEEP_SHOWN`) or the texture's old bytes, for
    /// good. Here, a source whose host slot is not made from its present
    /// view, or whose host copy was not filled from the bytes its memory
    /// holds now (`crate::texture::unchanged`), is uploaded on `list` (the
    /// bake's own, run before the bake) whatever the card's room and the
    /// pass's budget, and published with the others in `sync`. Returns
    /// the counts for the line ([`BAKE_SOURCES`]). `VICTORY_BAKE_SOURCES=0`:
    /// not done (only the pass, as before).
    fn bring_bake_sources(
        &self,
        list: &HostList,
        draw_list: &HostList,
        p: &HostPipeline,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
    ) -> Option<[u64; BAKE_SOURCE_COUNTS]> {
        if !bake_sources_on() {
            return None;
        }
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some(((view, _refs), key)) = host.prepare_bake_slot(index, handle) else { continue };
            n[1] += 1;
            let placed = crate::descriptor::host::placed_texture(&view);
            let resource = match placed.as_ref().or(Some(&view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => continue,
            };
            let mut first = 0;
            if let View::Placed(false, desc_words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(desc_words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    // Not there (yet): what the console reads there is no
                    // texture either.
                    n[6] += 1;
                    continue;
                }
            }
            let shown = host.texture_slot_made_from(index, handle);
            let had_copy = crate::resource::made_copy(resource).is_some();
            let Some(texture) = crate::resource::host_resource(resource) else {
                // The host refused it (its creation failed).
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            // A view placed in the memory of a texture the host writes, in
            // another format (`crate::resource::alias_of`): `readable`
            // copies that texture's texels into it on the host, no upload.
            // (Lighting tables read as R9G9B9E5: 6 to 13 sources a run were
            // counted as failed for want of an upload.)
            if crate::resource::is_aliased(resource) {
                // With `VICTORY_ALIAS_CAST=1`, publish a cast-eligible R9G9B9E5
                // alias slot BEFORE calling `readable()` so the relaxed-cast SRV
                // is created on `source` first and `readable()` takes the direct
                // cast path (transitioning `source` on `draw_list`) instead of
                // allocating an unused `OwnAlias` copy on `bake_list`.
                let published_cast = !shown
                    && crate::resource::alias_cast_on()
                    && crate::resource::is_r9g9b9e5_placed(resource)
                    && crate::resource::alias_cast_source(resource).is_some()
                    && host.publish_uploaded_slot(index, handle, key);
                if crate::resource::alias_cast_on()
                    && crate::resource::alias_cast_active(resource).is_some()
                {
                    readable(draw_list, ResourceType::Srv, &view);
                } else {
                    crate::texture::seed_pending(list, resource);
                    readable(list, ResourceType::Srv, &view);
                }
                n[if shown { 2 } else { 5 }] += 1;
                if !shown && !published_cast {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            let title_written = crate::texture::title_written(texture);
            let host_wrote = crate::texture::host_wrote(resource as usize);
            if !title_written || host_wrote {
                crate::texture::seed_pending(list, resource);
                // A texture the host renders to, writes or copied into: its
                // contents are the host's own; the slot only has to show it.
                if shown {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if shown && crate::texture::unchanged(resource, first) {
                n[2] += 1;
                continue;
            }
            // Why it is not what the bake must read: the slot shows
            // another view; the texture has no host copy yet; its host copy
            // holds other bytes than its memory now.
            n[if !shown { 3 } else if !had_copy { 4 } else { 7 }] += 1;
            // The pass recorded its upload on this list already (with
            // `BAKING`: read exactly at submission): nothing more to do.
            let on_bake_list = crate::texture::upload_listed(list, resource, first);
            if on_bake_list {
                sync.publish.push((index, handle, key));
                continue;
            }
            // Non-aliased `title_written` texture whose slot already binds this
            // exact `HostTexture` (`other_bytes`): record the upload inline on
            // the bake draw's own `draw_list` (strictly ordered before the bake
            // draw on the GPU) instead of `bake_list`, avoiding a synchronous
            // `execute_sync_internal(bake_list)` stall on `host.submitted.lock()`.
            let shows_other = shown && host.texture_slot_shows_other(index, handle);
            let inline_on_draw = bake_inline_other_bytes_eligible(
                shown,
                had_copy,
                shows_other,
                false,
                title_written,
                host_wrote,
                on_bake_list,
            );
            if inline_on_draw && crate::texture::upload_listed(draw_list, resource, first) {
                continue;
            }
            let target_list = if inline_on_draw { draw_list } else { list };
            // A view over a texture the host copied into takes its levels from
            // it first (`VICTORY_PLACED_COPIED=1`, `crate::texture::seed_later`).
            crate::texture::seed_pending(target_list, resource);
            let was_staged = crate::texture::is_staged(resource);
            let _ = crate::residency::take_staging_deferred();
            crate::texture::UPLOAD_STAGED.set(false);
            readable(target_list, ResourceType::Srv, &view);
            let why = if crate::residency::take_staging_deferred() {
                Some("its staging buffer was deferred")
            } else if crate::residency::upload_refused() {
                Some("uploads are refused for a moment after the host ran out of memory")
            } else if !crate::texture::UPLOAD_STAGED.get() {
                Some("no upload was recorded (no console layout, an XOR mode, or no staging buffer)")
            } else {
                None
            };
            if !was_staged {
                crate::texture::unstage(resource);
            }
            if let Some(why) = why {
                n[8] += 1;
                bake_source_failed(index, &view, why);
                continue;
            }
            if !inline_on_draw {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
        }
        Some(n)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `VICTORY_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        let bake_active = bake_ms > 0 || bake_sources_on();
        if compute || (early_ms == 0 && !bake_active) {
            return;
        }
        let pm4_fast = crate::pm4_fast::on();
        let is_bake = bake_active
            && if pm4_fast {
                p.meta.has_bake_shader
                    || (self.depth == 0
                        && self.targets.len() >= 4
                        && self
                            .targets
                            .first()
                            .and_then(|&t| crate::resource::texture_kind(t as This))
                            .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h)))
            } else {
                self.is_bake_draw(p)
            };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = if pm4_fast {
            FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame
        } else {
            FRAME.swap(frame, Ordering::Relaxed) != frame
        };
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                // Outstanding submissions may still be writing the constants and records
                // that flush_for_bake is about to read on the CPU.
                if bake_settle() {
                    let start = std::time::Instant::now();
                    crate::host::settle_for_fence();
                    BAKE_GATE_US.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
                    BAKE_GATED_READS.fetch_add(1, Ordering::Relaxed);
                }
                crate::texture::BAKING.set(exact);
                // (`VICTORY_CARD_TIMES=1`: a stamp only if it records work.)
                bake_list.card_bake();
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (VICTORY_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    PASS_BUDGET.set(None);
                }
                // Whatever the pass got to: the slots this very draw picks
                // from are what title memory holds (still uploading with
                // `BAKING`, on the bake's own list or inline on `list` for
                // already-shown `other_bytes` sources).
                if let Some(n) = self.bring_bake_sources(bake_list, list, p, heap, host, &mut sync) {
                    note_bake_sources(frame, n);
                }
                crate::texture::BAKING.set(false);
                if bake_list.has_recorded_work() {
                    bake_list.close();
                    gpu.execute_sync_internal(bake_list);
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                drain_pending_unclamp();
                if crate::descriptor::host::tex_pub_batch() {
                    host.publish_uploaded_slots_batch(&sync.publish);
                } else {
                    for (index, handle, key) in sync.publish {
                        let _ = host.publish_uploaded_slot(index, handle, key);
                    }
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view_held) {
                Some((View::Placed(false, resource, desc), _refs)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some((View::Shader(object, _), _refs)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        /// Marks this thread as the pass's while it runs
        /// (`crate::descriptor::IN_TEXTURE_PASS`).
        struct InPass(bool);
        impl Drop for InPass {
            fn drop(&mut self) {
                crate::descriptor::IN_TEXTURE_PASS.set(self.0);
            }
        }
        let _in_pass = InPass(crate::descriptor::IN_TEXTURE_PASS.replace(true));
        let entered = std::time::Instant::now();
        let mut memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        if !room && sweep_on_full() {
            request_idle_reclaim();
        }
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        let small_enabled = crate::resource::small_when_full();
        let mut small_made = 0u32;
        let baking = crate::texture::BAKING.get();
        before(0, || {
            // Room again: the slots held back while the card was full are
            // due now (`full_card_pass`), or ripe free pool holes just opened.
            if crate::resource::slots_room_to_wake(room, memory, frame) {
                host.texture_slots_room(frame);
            }
            if small_enabled && crate::resource::small_pending() {
                let available = if room { GROW_PER_PASS } else {
                    crate::pool::texture_room().saturating_sub(GROW_KEEP_FREE).min(GROW_PER_PASS)
                };
                if available > 0 {
                    crate::resource::grow_small(available);
                }
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            if baking {
                host.texture_slots_bake_written(frame);
            }
            host.texture_slots_short(frame);
            host.texture_slots_aborted_ahead(frame);
        });
        before(1, || {
            // The slots of textures whose first level with memory (levels
            // on demand), or whose host copy for one with more levels,
            // changed since the last pass are made again from it; those
            // whose new view's upload has run are made from that.
            drain_pending_unclamp();
            host.texture_views_remade();
            host.texture_slots_flip();
        });
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            before(0, || host.texture_slots_waiting(frame));
        }
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        // With thin lists and `VICTORY_THIN_UPLOAD_ORDER=1`: open from before
        // slots are taken out of the queue until the pass ends (including across
        // `heap_textures_par` under `VICTORY_TEXPAR=1`), so that a submission
        // claims the uploads it records ahead of a list that reads a slot it
        // took out (`crate::texture::hoist`).
        let mut _hoisting = (!baking && crate::texture::hoist::on()).then(crate::texture::hoist::open);
        let desc_fast = crate::descriptor::desc_slot_fast();
        type CheckedEntry = (u64, u64, u64, u8, u64);
        thread_local! {
            static DUE_VEC_SCRATCH: std::cell::RefCell<(Vec<(u32, u64)>, Vec<Option<CheckedEntry>>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        struct DueGuard {
            due: Vec<(u32, u64)>,
            known: Vec<Option<CheckedEntry>>,
            reuse: bool,
        }
        impl Drop for DueGuard {
            fn drop(&mut self) {
                if self.reuse {
                    let mut due = std::mem::take(&mut self.due);
                    let mut known = std::mem::take(&mut self.known);
                    due.clear();
                    known.clear();
                    if due.capacity() > 8192 {
                        due.shrink_to(8192);
                    }
                    if known.capacity() > 8192 {
                        known.shrink_to(8192);
                    }
                    DUE_VEC_SCRATCH.with_borrow_mut(|slot| {
                        if slot.0.capacity() < due.capacity() {
                            slot.0 = due;
                        }
                        if slot.1.capacity() < known.capacity() {
                            slot.1 = known;
                        }
                    });
                }
            }
        }
        // (And what the queue knew of each, `known`: see `Tells`.)
        let (mut due_guard, census) = before(2, || {
            let max = if baking { 1 << 16 } else { 4096 };
            if desc_fast {
                let (mut due, mut known) = DUE_VEC_SCRATCH.with_borrow_mut(std::mem::take);
                let census = host.texture_slots_due_known_into(frame, max, &mut due, &mut known);
                (DueGuard { due, known, reuse: true }, census)
            } else {
                let (due, known, census) = host.texture_slots_due_known(frame, max);
                (DueGuard { due, known, reuse: false }, census)
            }
        });
        let (due, known) = (&mut due_guard.due, &mut due_guard.known);
        if due.is_empty() {
            drop(_hoisting.take());
        }
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            before(2, || {
                let taken: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
                static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
                let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
                let (ahead, ahead_known, _) = host.texture_slots_due_known(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
                for (slot, knew) in ahead.into_iter().zip(ahead_known) {
                    if !taken.contains(&slot.0) {
                        due.push(slot);
                        known.push(knew);
                    }
                }
            });
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let pressured = crate::residency::pressured();
        let catchup_active = catchup && on_time >= 1024 && room && !pressured;
        let (per_frame, span) = if catchup_active { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                pressured,
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        // A frame's runs of the pass (its own and the early ones, not those
        // before a bake) within `VICTORY_TEXSPK_PASS_MS` together
        // ([`texspk_pass_ms`]).
        let frame_pass = !required && !baking && sync.is_none();
        let vram_budget = memory.map(|[budget, ..]| budget);
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                let cap = texspk_cap_ms(cap, vram_budget, room, pressured, catchup_active);
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let began = std::time::Instant::now();
        HEAP_TEXTURE_REST[7].fetch_add(began.duration_since(entered).as_nanos() as u64, Ordering::Relaxed);
        // The frame's pass, the early one, or the one before a bake.
        let kind = match PASS_BUDGET.get() {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        HEAP_TEXTURE_PASSES[kind].fetch_add(1, Ordering::Relaxed);
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        if !baking && sync.is_none() && crate::texture::par::enabled_for(due.len()) {
            return self.heap_textures_par(
                list,
                heap,
                host,
                due.as_slice(),
                known.as_slice(),
                frame,
                most,
                memory,
                room,
                small_enabled,
                required,
                frame_pass,
                span,
                bytes_at_most,
                began,
                kind,
                &sampled,
                &SPENT,
            );
        }
        let mut served = true;
        let mut tells = Tells::new(host);
        let pub_batch_on = crate::descriptor::host::tex_pub_batch();
        let mut pub_batch = pub_batch_on.then(|| crate::descriptor::host::PublishBatch::new(host, list));
        let fast_hash = crate::texture::hash_fast_active();
        use crate::descriptor::host::Told;
        for (&(index, write), &knew) in due.iter().zip(known.iter()) {
            let at_time = began.elapsed() > span;
            if at_time || SPENT.load(Ordering::Relaxed) >= bytes_at_most {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            let mark = if queue_batch() { host.texture_slot_write(index) } else { None };
            if !baking && sync.is_none() && mark == Some(0) {
                // Already left the queue (finished by a concurrent pass, read
                // through a table, made stale, or overwritten with a non-texture):
                // nothing to tell back (`TextureQueue::same` would drop it).
                continue;
            }
            outcome(slot_outcome::TAKEN);
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            // What the queue knew of it when the slots due were taken, while
            // its marks say it holds the write handed out still; else (or with
            // `VICTORY_QUEUE_BATCH=0`) asked now.
            let checked = match mark {
                Some(cur) if cur == write => knew,
                Some(0) => None,
                _ => rest(0, || host.texture_slot_checked(index)),
            };
            let mut recheck_changed = false;
            if let Some((at, len, print, looks, uploaded)) = checked {
                let looked = timed(0, || crate::texture::fingerprint(at, len));
                if looked == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::UNCHANGED);
                    tells.tell(index, write, next_recheck_told(frame, at, len, print, looks, uploaded));
                    continue;
                }
                recheck_changed = true;
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    if elsewhere.is_empty() {
                        tracing::warn!(
                            first_level = first,
                            blocks_shown_elsewhere = 0usize,
                            slot = index,
                            address = format_args!("{at:#x}"),
                            bytes = len,
                            frames_after_upload = frame.saturating_sub(uploaded),
                            looks,
                            changed = n + 1,
                            "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                        );
                    } else if n < 8 || n.is_multiple_of(1000) {
                        tracing::info!(
                            first_level = first,
                            blocks_shown_elsewhere = elsewhere.len(),
                            slot = index,
                            address = format_args!("{at:#x}"),
                            bytes = len,
                            frames_after_upload = frame.saturating_sub(uploaded),
                            looks,
                            changed = n + 1,
                            "a texture picked by index changed through an aliased address: uploaded again"
                        );
                    }
                }
            }
            let mut partly = None;
            // The level its views begin at is to move toward more detail once
            // this look's upload has run: the texture, the level, and where
            // its memory starts (`VICTORY_PARTLY_CLAMP=1`).
            let mut shown_lower: Option<(usize, u32, u64)> = None;
            let mut there = None;
            let mut placed_len = 1u64;
            // With `VICTORY_FIRST_UPLOAD_SIZED=1`: whether the slot shows a
            // texture (not a buffer), which alone is weighed against the room.
            let sized = first_upload_sized() || crate::resource::keep_free_bytes() > 0;
            let mut is_texture = !sized;
            let mut first_upload = false;
            let mut pressure_upload = false;
            // The view the slot holds now, read once for the looks below.
            let (held, held_key) = rest(1, || {
                heap.handle(index).and_then(|handle| host.deferred_texture_source(index, handle))
                    .map_or((None, None), |(view, key)| (Some(view), key))
            });
            if let Some((View::Placed(false, resource, desc), _)) = &held
                && (!sized || resource[0] != 1)
            {
                is_texture = true;
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                placed_len = len;
                let mapped = timed(1, || crate::texture::mapped_bytes(address as *const u8, len as usize));
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::AWAY);
                    // Streamed out: what the slot showed is let go.
                    if crate::descriptor::host::tex_skip() || desc_fast {
                        let away_state = rest(0, || host.texture_slot_gone_state(index));
                        let can_park = away_state != crate::descriptor::host::AwayState::Counting
                            && (address == 0 || host.texture_slot_in_spans_exclusively(index));
                        tells.tell(index, write, if can_park {
                            Told::ParkAway(frame, most, address == 0)
                        } else {
                            Told::Later(frame, most)
                        });
                    } else {
                        rest(0, || host.texture_slot_gone(index));
                        tells.tell(index, write, Told::Later(frame, most));
                    }
                    continue;
                }
                rest(0, || host.texture_slot_here(index));
                there = Some(mapped);
                if mapped < len {
                    if mapped <= rest(0, || host.texture_slot_mapped(index)) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::NO_MORE);
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
                // With `VICTORY_PARTLY_CLAMP=1`: shown from its first whole
                // level while partly mapped, and expanded toward more detail
                // (or where its view says) once the upload that fills those
                // levels has finished on the GPU.
                shown_lower = check_partly_clamp(list, &held, sized, partly);
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            // With `VICTORY_FIRST_UPLOAD_SIZED=1` the view is classified and
            // sized from one copy of its resource's description, taken under
            // the views' read lock while the slot's record still names this
            // very view (`descriptor::shader_view_snapshot`: the title's last
            // release goes through that lock as writer before the resource is
            // freed). A record changed since `held` was read weighs nothing
            // and is looked at again later (PORT-REVIEW finding 4); without
            // the switch, as before (two reads through the view's pointer).
            if sized
                && let Some((view @ View::Shader(..), _)) = &held
            {
                match heap.handle(index).and_then(|handle| crate::descriptor::shader_view_snapshot(handle, view)) {
                    None => {
                        outcome(slot_outcome::NOTHING);
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    Some(crate::resource::ShaderViewLooks::Buffer) => {}
                    Some(crate::resource::ShaderViewLooks::HostFilled) => {
                        outcome(slot_outcome::NOTHING);
                        HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                        tells.tell(index, write, Told::Done(None));
                        continue;
                    }
                    Some(crate::resource::ShaderViewLooks::Texture(bytes)) => {
                        is_texture = true;
                        placed_len = bytes.unwrap_or(1);
                    }
                }
            } else if let Some((View::Shader(object, _), _)) = held
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if is_texture
                && crate::resource::reserve_refuses_with(
                    memory,
                    placed_len,
                    || {
                        heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle))
                            || view_already_has_copy(&held, None)
                    },
                    || reserve_new_bytes_for_view(&held, placed_len),
                )
            {
                let small = small_enabled
                    && small_made < SMALL_PER_PASS
                    && crate::resource::small_room(memory)
                    && rest(1, || match &held {
                        Some((View::Shader(object, _), _)) => crate::resource::make_small(*object as This),
                        Some((View::Placed(false, resource, desc), _)) if resource[0] != 1 => {
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            crate::resource::texture_at(address, resource).is_some_and(crate::resource::make_small)
                        }
                        _ => false,
                    });
                if small {
                    pressure_upload = true;
                    small_made += 1;
                } else {
                    refused += 1;
                    outcome(slot_outcome::HELD);
                    if let Some(handle) = heap.handle(index) {
                        rest(0, || host.texture_slot_release_other_on_full(index, handle));
                    }
                    if sweep_on_full() {
                        request_idle_reclaim();
                    }
                    if full_card_pass() {
                        tells.tell(index, write, Told::Held(frame + most));
                        if refused > 1024 {
                            break;
                        }
                    } else {
                        tells.tell(index, write, Told::Later(frame, most));
                        if refused > 256 {
                            break;
                        }
                    }
                    continue;
                }
            }
            if !pressure_upload && !room && is_texture {
                let made = rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)));
                let covers = made || view_already_has_copy(&held, None);
                let has_its_texture = reupload_when_full() && covers;
                if !has_its_texture {
                    // A slot with no host texture at all is the black face:
                    // `reupload_when_full` cannot help it. Admit a bounded
                    // number of first uploads just over the line, up to the
                    // hard 80% ceiling that keeps the target/buffer reserves.
                    let reserve = placed_len;
                    // With the small textures apart (`VICTORY_POOL_SMALL_APART=1`):
                    // what the pool this placed texture will be cut from says, the
                    // card's memory it adds now and that pool's free bytes
                    // (pool.rs `first_upload_fit`); a free block of the other
                    // pool is no room for it. A texture object's view: as before.
                    // Asked only where a new block could reach the budget
                    // (`crate::pool::first_upload_near_budget`). Farther below the
                    // budget, pool growth cannot veto room. The shared window
                    // still meters title bytes using the regular pool's credit.
                    // `VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB=N` asks the same
                    // pool also where only its margin could refuse (within `N`
                    // more of the budget), and charges what that answer adds
                    // (`margin_added`; PORT-REVIEW finding 11); that farther
                    // answer is the margin's alone, `fit` is as before.
                    let ask_pool = match (&held, memory) {
                        (Some((View::Placed(false, resource, desc), _)), Some([budget, used, ..]))
                            if crate::pool::small_apart_active() =>
                        {
                            Some(move |check_margin: bool| {
                                let first = crate::resource::first_mip(desc);
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::first_upload_pool_answer(resource, address, first, reserve, budget, used, check_margin)
                            })
                        }
                        _ => None,
                    };
                    let (allowed, fit) = rest(6, || crate::resource::room_for_first_upload(memory, reserve, ask_pool));
                    first_upload = allowed
                        // Both checks use the bytes this upload actually
                        // takes. The old 64 MiB floor let only two small
                        // faces through per window and could refuse a face
                        // while hundreds of MiB were still under the hard
                        // ceiling. The window bounds the total per 5 s.
                        && first_upload_reserve(reserve, memory, reserve, fit);
                    let small = !first_upload
                        && small_enabled
                        && small_made < SMALL_PER_PASS
                        && crate::resource::small_room(memory)
                        && rest(1, || match &held {
                            Some((View::Shader(object, _), _)) => crate::resource::make_small(*object as This),
                            Some((View::Placed(false, resource, desc), _)) if resource[0] != 1 => {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, resource).is_some_and(crate::resource::make_small)
                            }
                            _ => false,
                        });
                    if small {
                        pressure_upload = true;
                        small_made += 1;
                    } else if !first_upload {
                        refused += 1;
                        outcome(slot_outcome::HELD);
                        if let Some(handle) = heap.handle(index) {
                            rest(0, || host.texture_slot_release_other_on_full(index, handle));
                        }
                        if full_card_pass() {
                            // Held back for the frames of about four seconds
                            // (`most`), or until the card has room; the pass
                            // goes on, within a count that bounds one pass.
                            tells.tell(index, write, Told::Held(frame + most));
                            if refused > 1024 {
                                break;
                            }
                        } else if refused > 256 {
                            break;
                        }
                        continue;
                    }
                    let n = if first_upload { HEAP_TEXTURES_FIRST_FULL.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
                    if n == 1 || n > 0 && n.is_multiple_of(250) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            bytes = reserve,
                            "a first host texture was admitted just over the room line (black face fix)"
                        );
                    }
                } else {
                    let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(500) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            "a texture already on the card is brought up to date although the card has no room for new ones"
                        );
                    }
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !rest(6, || crate::residency::admit_texture_pass(required)) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            let shows_other = !baking
                && !sync_bake
                && crate::resource::held_only()
                && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let (late, already_made) = if !shows_other && !baking && !sync_bake && crate::descriptor::host::show_after() {
                match rest(1, || heap.handle(index).map(|handle| host.texture_slot_made_from(index, handle))) {
                    Some(true) => (false, true),
                    Some(false) => (true, false),
                    None => (false, false),
                }
            } else {
                (false, false)
            };
            let (view, upload_key) = timed(6, || {
                if sync_bake {
                    match heap.handle(index).and_then(|handle| host.prepare_bake_slot(index, handle)) {
                        Some((view, key)) => (Some(view), Some(key)),
                        None => (None, None),
                    }
                } else if shows_other || late || (pub_batch_on && already_made) {
                    // The view read at the start of this slot's turn (read
                    // again, the views' table was asked twice a slot). When
                    // `already_made`, `host.mirror` would only re-read the same
                    // view without writing the slot.
                    (held, held_key)
                } else {
                    (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                }
            });
            let bake_key = if sync_bake { upload_key } else { None };
            let view = view.as_ref().map(|(view, _)| view);
            // (`nothing`: the slot has nothing to bring up to date.)
            let at_once = |nothing: bool, pub_batch: &mut Option<crate::descriptor::host::PublishBatch<'_>>| {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                    shown(0, || {
                        if let Some(batch) = pub_batch.as_mut() {
                            let _ = batch.mirror(index, handle, true);
                        } else {
                            let _ = host.mirror(index, handle, true);
                        }
                    });
                }
            };
            let placed = timed(6, || {
                view.and_then(if pub_batch_on {
                    crate::descriptor::host::placed_texture_cached
                } else {
                    crate::descriptor::host::placed_texture
                })
            });
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    let skip_empty_mirror = desc_fast
                        && view.is_none()
                        && host.shows_none(index)
                        && !host.is_spanned(index)
                        && !host.is_buffered(index);
                    if !skip_empty_mirror {
                        at_once(true, &mut pub_batch);
                    }
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            };
            // A view over a texture the host copied into takes its levels from
            // it first (`VICTORY_PLACED_COPIED=1`, `crate::texture::seed_later`).
            crate::texture::seed_pending(list, resource);
            let Ok(texture) = timed(5, || crate::resource::host_resource_for_upload(resource)) else {
                served = false;
                break;
            };
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = rest(6, || texture.is_some_and(crate::texture::title_written));
            if !title_fills {
                at_once(true, &mut pub_batch);
                // a render target, a depth or unordered access texture: the host's own
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = rest(6, || crate::texture::is_staged(resource));
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let (same, same_print) = if tabled {
                (false, None)
            } else if fast_hash {
                let need_print = partly.is_none() && heap_recheck();
                timed(2, || {
                    crate::texture::unchanged_fast(
                        resource,
                        first,
                        need_print,
                        recheck_changed,
                    )
                })
            } else {
                (timed(2, || crate::texture::unchanged(resource, first)), None)
            };
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::SAME);
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || {
                            if let Some(batch) = pub_batch.as_mut() {
                                let _ = batch.mirror(index, handle, true);
                            } else {
                                let _ = host.mirror(index, handle, true);
                            }
                        });
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let Some(handle) = heap.handle(index) {
                            shown(1, || {
                                if let Some(batch) = pub_batch.as_mut() {
                                    batch.show_after(index, handle, upload_key);
                                } else {
                                    host.texture_slot_show_after(list, index, handle, upload_key);
                                }
                            });
                        }
                    } else {
                        at_once(false, &mut pub_batch);
                    }
                }
                if let Some(sl) = shown_lower {
                    // The host copy already holds these bytes (or an earlier
                    // upload is in flight): expand and remake every slot once
                    // submissions begun so far have finished on the GPU.
                    defer_partly_expand(list, sl);
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = rest(2, || {
                    if again.is_none() && heap_recheck() {
                        same_print.or_else(|| {
                            crate::texture::title_span(resource, first)
                                .map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                        })
                    } else {
                        None
                    }
                });
                tells.tell(index, write, match memory {
                    Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                    None => Told::Done(again),
                });
                continue;
            }
            // The first upload of a texture no list has used (and, with
            // `VICTORY_UPLOAD_AHEAD_MORE=1`, sharp-mip upgrades that replaced
            // an older copy): on a queue of its own, and the slot shows it as
            // soon as that has run.
            let ahead_more = crate::texture::ahead::more();
            let ahead = if !ahead_more {
                if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                    rest(3, || {
                        crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                    })
                } else {
                    None
                }
            } else if !tabled && (late || shows_other) {
                let fresh = !shows_other && texture.is_some_and(crate::pool::fresh);
                if fresh || shows_other {
                    rest(3, || {
                        crate::texture::ahead::take_slot(
                            resource,
                            first,
                            there.filter(|_| partly.is_none()).unwrap_or(u64::MAX),
                            shows_other,
                            fresh,
                        )
                    })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                rest(3, || {
                    if let Some(handle) = heap.handle(index) {
                        if shows_other {
                            host.texture_slot_flip_ahead(job, index, handle, upload_key);
                        } else if let Some(batch) = pub_batch.as_mut() {
                            batch.show_ahead(job, index, handle, upload_key);
                        } else {
                            host.texture_slot_show_ahead(job, index, handle, upload_key);
                        }
                    }
                    if let Some((texture, from, address)) = shown_lower.take() {
                        job.then(move || {
                            crate::resource::show_whole_from(texture as This, from);
                            PARTLY_CLAMPED[1].fetch_add(1, Ordering::Relaxed);
                            crate::descriptor::host::levels_changed(address);
                        });
                    }
                    if let Taken::New(job) = ahead {
                        crate::texture::ahead::send(job);
                    }
                });
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let shows_other = shows_other && ahead.is_none();
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            let mut upload_recorded = ahead.is_some();
            if let Some(view) = view
                && ahead.is_none()
            {
                let was_listed = crate::texture::upload_listed(list, resource, first);
                crate::texture::UPLOAD_STAGED.set(false);
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                timed(3, || readable(list, sampled.kind, view));
                crate::texture::PICKING.set(None);
                upload_recorded = texture_pass_upload_recorded(
                    was_listed,
                    crate::texture::UPLOAD_STAGED.get(),
                    resource,
                );
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if !upload_recorded && (shows_other || late) {
                tells.tell(index, write, Told::Later(frame, most));
                continue;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                shown(2, || {
                    if let Some(batch) = pub_batch.as_mut() {
                        batch.flip(index, handle, upload_key);
                    } else {
                        host.texture_slot_flip(list, index, handle, upload_key);
                    }
                });
            }
            if late && let Some(handle) = heap.handle(index) {
                shown(1, || {
                    if let Some(batch) = pub_batch.as_mut() {
                        batch.show_after(index, handle, upload_key);
                    } else {
                        host.texture_slot_show_after(list, index, handle, upload_key);
                    }
                });
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let ahead_detached = ahead_more && ahead.is_some();
            let (bytes, whole) = rest(5, || {
                if let Some(taken) = ahead.as_ref().filter(|_| ahead_detached) {
                    taken.staged_info(resource, there.is_none())
                } else {
                    crate::texture::staged(resource, there.is_none()).unwrap_or((0, true))
                }
            });
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if let Some(sl) = shown_lower {
                // The upload of what was mapped since is in this list: defer
                // `show_whole_from` until this submission finishes on the GPU
                // so concurrent SRV creation never samples unuploaded finer mips.
                defer_partly_expand(list, sl);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(again));
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
            let staged_fingerprint = rest(2, || {
                let memory = if again.is_none() && heap_recheck() {
                    if let Some(taken) = ahead.as_ref().filter(|_| ahead_detached) {
                        Some(taken.memory())
                    } else {
                        crate::texture::staged_memory(resource)
                    }
                } else {
                    None
                };
                memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
            });
            if !ahead_detached {
                rest(6, || crate::texture::unstage(resource));
            }
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if first_upload || ((room || pressure_upload) && since_asked >= 32 << 20) {
                since_asked = 0;
                // With `VICTORY_FIRST_UPLOAD_FRESH=1` (upstream #1805) the next
                // first-upload decision of this pass weighs this same sample.
                if pressure_upload || first_upload_fresh() || crate::resource::keep_free_bytes() > 0 {
                    (memory, room) = rest(6, || {
                        let current = crate::host::host().and_then(|h| h.video_memory());
                        (current, crate::resource::room(current))
                    });
                } else {
                    room = rest(6, || crate::resource::room(crate::host::host().and_then(|h| h.video_memory())));
                }
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            tells.tell(index, write, match staged_fingerprint {
                // Whole and uploaded: looked at again (see above).
                Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                None => Told::Done(again),
            });
        }
        // Flush any batched neutral writes, deferred flips, and queue updates
        // before returning or closing the command list.
        if let Some(batch) = pub_batch.as_mut() {
            let started = std::time::Instant::now();
            batch.flush_neutrals();
            let ns = started.elapsed().as_nanos() as u64;
            HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
            HEAP_TEXTURE_SHOWN[1].fetch_add(ns, Ordering::Relaxed);

            let started = std::time::Instant::now();
            batch.flush_flips();
            let ns = started.elapsed().as_nanos() as u64;
            HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
            HEAP_TEXTURE_SHOWN[2].fetch_add(ns, Ordering::Relaxed);

            rest(0, || batch.flush_queue());
        }
        // Told before anything after the loop looks at the queue.
        tells.flush();
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }
}

/// Whether `heap_textures_par` checks the wall-clock time cap before
/// creating/growing host textures in Phase 2a and finishes already-staged
/// upload entries in Phase 3 instead of abandoning newly allocated empty
/// `HostTexture`s (`VICTORY_TEXPAR_BATCH_SAFE=1`; off by default).
fn texpar_batch_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| texpar_batch_safe_from(std::env::var_os("VICTORY_TEXPAR_BATCH_SAFE").as_deref()))
}

fn texpar_batch_safe_from(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_some_and(|v| v == "1")
}

/// Phase 2a collection stop condition: with `VICTORY_TEXPAR_BATCH_SAFE=1`,
/// stop collecting before mutating `want_level` / `host_resource_for_upload`
/// once the wall-clock cap `span` is exceeded (not only on byte caps).
fn texpar_batch_stop_collect(batch_safe: bool, at_time: bool, byte_capped: bool) -> bool {
    byte_capped || (batch_safe && at_time)
}

/// Phase 3 abort condition for an already-allocated `PendingSlot::Upload`:
/// with `VICTORY_TEXPAR_BATCH_SAFE=1`, never abandon an entry whose
/// `HostTexture` was already created/grown in Phase 2a and staged in Phase 2b;
/// enforce the cap right after the bounded sub-batch completes.
fn texpar_batch_abort_staged_upload(batch_safe: bool, at_time: bool, byte_capped: bool) -> bool {
    !batch_safe && (at_time || byte_capped)
}

impl State {
    /// Parallel wave execution of [`State::heap_textures`] (`VICTORY_TEXPAR`).
    ///
    /// Runs independent per-slot checks, `mapped_bytes`, `unchanged`,
    /// `fingerprint`, and detached `Staging` construction across
    /// `land::each_texpar` workers in bounded 64-slot waves, while keeping
    /// VRAM admission, command-list recording, descriptor publishing, and
    /// `TextureQueue` updates strictly ordered and single-threaded.
    #[allow(clippy::too_many_arguments)]
    fn heap_textures_par(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        due: &[(u32, u64)],
        known: &[Option<(u64, u64, u64, u8, u64)>],
        frame: u64,
        most: u64,
        mut memory: Option<[u64; 4]>,
        mut room: bool,
        small_enabled: bool,
        required: bool,
        frame_pass: bool,
        span: std::time::Duration,
        bytes_at_most: u64,
        began: std::time::Instant,
        kind: usize,
        sampled: &UsedResource,
        spent: &AtomicU64,
    ) -> bool {
        use crate::descriptor::host::Told;
        use crate::texture::par::{self, PreOutcome, PreShader, StageJob};

        struct UploadEntry {
            index: u32,
            write: u64,
            again_in: u64,
            recheck_changed: Option<(u64, u64, u8, u64)>,
            is_placed: bool,
            held: Option<crate::descriptor::HeldView>,
            upload_key: Option<u64>,
            resource: This,
            copy: std::sync::Arc<crate::resource::HostTexture>,
            first: u32,
            effective_first: u32,
            there: Option<u64>,
            partly: Option<u64>,
            shown_lower: Option<(usize, u32, u64)>,
            shows_other: bool,
            late: bool,
            first_upload: bool,
            pressure_upload: bool,
            pre_print: Option<(u64, u64, u64)>,
            already_counted_taken: bool,
            pre_show_later: Option<bool>,
        }

        enum PendingSlot {
            Deferred(usize),
            Upload(Box<UploadEntry>, usize),
        }

        #[derive(Default)]
        struct ParScratch {
            wave: par::WaveScratch,
            seen_resources: Vec<usize>,
            batch_resources: Vec<usize>,
            jobs: Vec<StageJob>,
        }

        thread_local! {
            static PAR_SCRATCH: std::cell::RefCell<ParScratch> =
                std::cell::RefCell::new(ParScratch::default());
        }

        struct ParScratchGuard {
            inner: ParScratch,
            reuse: bool,
        }

        impl Drop for ParScratchGuard {
            fn drop(&mut self) {
                self.inner.wave.clear();
                self.inner.seen_resources.clear();
                self.inner.batch_resources.clear();
                self.inner.jobs.clear();
                if self.reuse {
                    if self.inner.seen_resources.capacity() > 512 {
                        self.inner.seen_resources.shrink_to(512);
                    }
                    if self.inner.batch_resources.capacity() > 256 {
                        self.inner.batch_resources.shrink_to(256);
                    }
                    if self.inner.jobs.capacity() > 256 {
                        self.inner.jobs.shrink_to(256);
                    }
                    let taken = std::mem::take(&mut self.inner);
                    PAR_SCRATCH.with_borrow_mut(|slot| {
                        *slot = taken;
                    });
                }
            }
        }

        enum WaveSource<'a> {
            Legacy(Vec<par::PreSlot>),
            Fast(&'a mut par::WaveScratch),
        }

        impl WaveSource<'_> {
            #[inline]
            fn len(&self) -> usize {
                match self {
                    Self::Legacy(v) => v.len(),
                    Self::Fast(s) => s.len(),
                }
            }

            #[inline]
            fn likely_upload(&self, i: usize) -> bool {
                match self {
                    Self::Legacy(v) => v[i].likely_upload(),
                    Self::Fast(s) => s.likely_upload(i),
                }
            }

            #[inline]
            fn any_likely_upload_after(&self, i: usize) -> bool {
                let len = self.len();
                (i + 1..len).any(|k| self.likely_upload(k))
            }

            #[inline]
            fn ready_ref(&self, i: usize) -> Option<&par::PreReady> {
                match self {
                    Self::Legacy(v) => match &v[i].outcome {
                        PreOutcome::Ready(r) => Some(r),
                        _ => None,
                    },
                    Self::Fast(s) => s.ready_ref(i),
                }
            }

            #[inline]
            fn take_slot(&mut self, i: usize) -> (par::PreSlot, Option<par::PreReady>) {
                match self {
                    Self::Legacy(v) => (
                        std::mem::replace(&mut v[i], par::PreSlot { outcome: PreOutcome::Skip }),
                        None,
                    ),
                    Self::Fast(s) => s.take_slot(i),
                }
            }

            #[inline]
            fn take_ready(&mut self, i: usize) -> par::PreReady {
                match self.take_slot(i) {
                    (par::PreSlot { outcome: PreOutcome::Ready(r) }, _) => *r,
                    (_, Some(r)) => r,
                    _ => unreachable!("expected Ready slot"),
                }
            }
        }

        let threads = par::threads();
        let mt = par::mt_on();
        let batch_safe = texpar_batch_safe();
        let desc_fast = crate::descriptor::desc_slot_fast();
        let precheck_meta = mt || desc_fast;
        let q_batch = queue_batch();
        let sized = first_upload_sized() || crate::resource::keep_free_bytes() > 0;
        let recheck_on = heap_recheck();
        let mut since_asked = 0u64;
        let mut refused = 0usize;
        let mut small_made = 0u32;
        let mut served = true;
        let mut tells = Tells::new(host);
        let mut par_guard = ParScratchGuard {
            inner: if desc_fast {
                PAR_SCRATCH.with_borrow_mut(std::mem::take)
            } else {
                ParScratch {
                    wave: par::WaveScratch::default(),
                    seen_resources: Vec::with_capacity(par::CHUNK),
                    batch_resources: Vec::new(),
                    jobs: Vec::new(),
                }
            },
            reuse: desc_fast,
        };
        let ParScratch { wave: wave_scratch, seen_resources, batch_resources, jobs } = &mut par_guard.inner;
        let mut pending: Vec<PendingSlot> = Vec::with_capacity(par::UPLOAD_BATCH);
        let mut deferred_mirrors: Vec<(u32, u64, u8)> = if mt { Vec::with_capacity(par::CHUNK) } else { Vec::new() };

        let flush_mirrors = |mirrors: &mut Vec<(u32, u64, u8)>| {
            if mirrors.is_empty() {
                return;
            }
            let mut pairs: Vec<(u32, u64)> = Vec::with_capacity(mirrors.len());
            let mut at_once_n = 0u64;
            let mut flip_n = 0u64;
            for &(idx, handle, kind_tag) in mirrors.iter() {
                pairs.push((idx, handle));
                if kind_tag == 2 {
                    flip_n += 1;
                } else {
                    at_once_n += 1;
                }
            }
            let ns = par::parallel_mirror_batch(host, &pairs, threads);
            HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
            let total = at_once_n + flip_n;
            if total > 0 {
                let ns_at_once = ((u128::from(ns) * u128::from(at_once_n)) / u128::from(total)) as u64;
                HEAP_TEXTURE_SHOWN[0].fetch_add(ns_at_once, Ordering::Relaxed);
                HEAP_TEXTURE_SHOWN[2].fetch_add(ns.saturating_sub(ns_at_once), Ordering::Relaxed);
                HEAP_TEXTURE_SHOWN[3].fetch_add(at_once_n, Ordering::Relaxed);
                HEAP_TEXTURE_SHOWN[5].fetch_add(flip_n, Ordering::Relaxed);
            }
            mirrors.clear();
        };

        let emit_recheck_changed = |index: u32, at: u64, len: u64, looks: u8, uploaded: u64| {
            let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                    View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                    _ => 0,
                });
                if elsewhere.is_empty() {
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = 0usize,
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                } else if n < 8 || n.is_multiple_of(1000) {
                    tracing::info!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed through an aliased address: uploaded again"
                    );
                }
            }
        };

        let mut pos = 0usize;
        'waves: while pos < due.len() {
            let at_time = began.elapsed() > span;
            if at_time || spent.load(Ordering::Relaxed) >= bytes_at_most {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            let end = (pos + par::CHUNK).min(due.len());
            let wave_due = &due[pos..end];
            let wave_known = &known[pos..end];
            let mut wave_handles = [None; par::CHUNK];
            for (dst, &(index, _)) in wave_handles.iter_mut().zip(wave_due) {
                *dst = heap.handle(index);
            }
            let (mut pre_wave, timings) = if desc_fast {
                let timings = par::prepare_wave_fast(
                    wave_scratch,
                    wave_due,
                    wave_known,
                    &wave_handles[..wave_due.len()],
                    host,
                    q_batch,
                    sized,
                    recheck_on,
                    mt,
                    threads,
                );
                (WaveSource::Fast(wave_scratch), timings)
            } else {
                let (v, timings) = par::prepare_wave(
                    wave_due,
                    wave_known,
                    &wave_handles[..wave_due.len()],
                    host,
                    q_batch,
                    sized,
                    recheck_on,
                    mt,
                    threads,
                );
                (WaveSource::Legacy(v), timings)
            };
            HEAP_TEXTURE_NANOS[0].fetch_add(timings.look, Ordering::Relaxed);
            HEAP_TEXTURE_REST[1].fetch_add(timings.view, Ordering::Relaxed);
            HEAP_TEXTURE_NANOS[1].fetch_add(timings.map, Ordering::Relaxed);
            HEAP_TEXTURE_NANOS[2].fetch_add(timings.same, Ordering::Relaxed);
            HEAP_TEXTURE_REST[2].fetch_add(timings.prt, Ordering::Relaxed);

            seen_resources.clear();
            let mut i = 0usize;
            while i < pre_wave.len() {
                let at_time = began.elapsed() > span;
                if at_time || spent.load(Ordering::Relaxed) >= bytes_at_most {
                    HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                    served = false;
                    break 'waves;
                }

                // Helper closure-equivalent: commit one non-batched slot at `slot_i` in exact serial order.
                // Returns `Ok(Some(UploadEntry))` if this slot is eligible for parallel staging batching,
                // `Ok(None)` if fully committed, `Err(true)` to break pass cleanly, `Err(false)` on device removed.
                let commit_slot = |slot_i: usize,
                                   pre_slot: par::PreSlot,
                                   pre_ready: Option<par::PreReady>,
                                   allow_batch: bool,
                                   memory: &mut Option<[u64; 4]>,
                                   room: &mut bool,
                                   since_asked: &mut u64,
                                   refused: &mut usize,
                                   small_made: &mut u32,
                                   tells: &mut Tells<'_>,
                                   seen_resources: &mut Vec<usize>,
                                   deferred_mirrors: &mut Vec<(u32, u64, u8)>,
                                   served: &mut bool|
                 -> Result<Option<UploadEntry>, bool> {
                    let (index, write) = wave_due[slot_i];
                    let mut again_in = RECHECK_FRAMES[0];
                    let mut partly = None;
                    let mut shown_lower = None;
                    let mut there = None;
                    let mut placed_len = 1u64;
                    let mut is_texture = !sized;
                    let mut first_upload = false;
                    let mut pressure_upload = false;
                    let mut pre_same = None;
                    let mut pre_print = None;
                    let mut pre_shows_other = None;
                    let mut pre_made_from = None;
                    let mut existing_res = None;
                    let mut existing_copy = None;
                    let mut pre_tabled = None;
                    let mut pre_host_wrote = None;
                    let mut pre_aliased = None;
                    let held;
                    let held_key;

                    let ready_payload = match pre_slot.outcome {
                        PreOutcome::Skip => return Ok(None),
                        PreOutcome::Unchanged { at, len, print, looks, uploaded } => {
                            outcome(slot_outcome::TAKEN);
                            HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                            outcome(slot_outcome::UNCHANGED);
                            tells.tell(index, write, match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                                Some(wait) => Told::Recheck(frame + wait, (at, len), print, looks + 1, uploaded),
                                None => Told::Done(None),
                            });
                            return Ok(None);
                        }
                        PreOutcome::Away { recheck_changed, address } => {
                            outcome(slot_outcome::TAKEN);
                            if let Some((at, len, looks, uploaded)) = recheck_changed {
                                emit_recheck_changed(index, at, len, looks, uploaded);
                            }
                            HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                            outcome(slot_outcome::AWAY);
                            if crate::descriptor::host::tex_skip() || desc_fast {
                                let away_state = rest(0, || host.texture_slot_gone_state(index));
                                let can_park = away_state != crate::descriptor::host::AwayState::Counting
                                    && (address == 0 || host.texture_slot_in_spans_exclusively(index));
                                tells.tell(index, write, if can_park {
                                    Told::ParkAway(frame, most, address == 0)
                                } else {
                                    Told::Later(frame, most)
                                });
                            } else {
                                rest(0, || host.texture_slot_gone(index));
                                tells.tell(index, write, Told::Later(frame, most));
                            }
                            return Ok(None);
                        }
                        PreOutcome::NeedSerial => None,
                        PreOutcome::Ready(ready) => Some(*ready),
                        PreOutcome::ReadyInline(_) => Some(pre_ready.expect("inline ready payload")),
                    };

                    if let Some(ready) = ready_payload {
                        outcome(slot_outcome::TAKEN);
                        if let Some((at, len, looks, uploaded)) = ready.recheck_changed {
                            if recheck_soon() {
                                again_in = 1;
                            }
                            emit_recheck_changed(index, at, len, looks, uploaded);
                        }
                        held = ready.held;
                        held_key = ready.held_key;
                        pre_same = ready.pre_same;
                        pre_print = ready.pre_print;
                        pre_shows_other = ready.pre_shows_other;
                        pre_made_from = ready.pre_made_from;
                        existing_res = ready.existing_res;
                        existing_copy = ready.existing_copy;
                        pre_tabled = ready.pre_tabled;
                        pre_host_wrote = ready.pre_host_wrote;
                        pre_aliased = ready.pre_aliased;
                        if let Some(p) = ready.placed {
                            is_texture = true;
                            placed_len = p.placed_len;
                            rest(0, || host.texture_slot_here(index));
                            there = Some(p.mapped);
                            if p.mapped < p.placed_len {
                                if p.mapped <= rest(0, || host.texture_slot_mapped(index)) {
                                    HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                                    outcome(slot_outcome::NO_MORE);
                                    tells.tell(index, write, Told::Later(frame, most));
                                    return Ok(None);
                                }
                                if !crate::texture::committed(p.address as *const u8, 1) {
                                    HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                                }
                                partly = Some(p.mapped);
                            }
                            shown_lower = check_partly_clamp(list, &held, sized, partly);
                        }
                        if let Some(sh) = ready.shader {
                            match sh {
                                PreShader::SizedMissing => {
                                    outcome(slot_outcome::NOTHING);
                                    tells.tell(index, write, Told::Later(frame, most));
                                    return Ok(None);
                                }
                                PreShader::SizedBuffer | PreShader::UnsizedOther => {}
                                PreShader::SizedHostFilled | PreShader::UnsizedHostFilled => {
                                    outcome(slot_outcome::NOTHING);
                                    HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                                    tells.tell(index, write, Told::Done(None));
                                    return Ok(None);
                                }
                                PreShader::SizedTexture(bytes) => {
                                    is_texture = true;
                                    placed_len = bytes;
                                }
                            }
                        }
                    } else {
                        let mark = if q_batch { host.texture_slot_write(index) } else { None };
                        if mark == Some(0) {
                            return Ok(None);
                        }
                        outcome(slot_outcome::TAKEN);
                        let checked = match mark {
                            Some(cur) if cur == write => wave_known[slot_i],
                            Some(0) => None,
                            _ => rest(0, || host.texture_slot_checked(index)),
                        };
                        if let Some((at, len, print, looks, uploaded)) = checked {
                            let looked = timed(0, || crate::texture::fingerprint(at, len));
                            if looked == print {
                                HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                                outcome(slot_outcome::UNCHANGED);
                                tells.tell(index, write, match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                                    Some(wait) => Told::Recheck(frame + wait, (at, len), print, looks + 1, uploaded),
                                    None => Told::Done(None),
                                });
                                return Ok(None);
                            }
                            if recheck_soon() {
                                again_in = 1;
                            }
                            emit_recheck_changed(index, at, len, looks, uploaded);
                        }
                        let pair = rest(1, || {
                            heap.handle(index)
                                .and_then(|handle| host.deferred_texture_source(index, handle))
                                .map_or((None, None), |(view, key)| (Some(view), key))
                        });
                        held = pair.0;
                        held_key = pair.1;
                        if let Some((View::Placed(false, resource, desc), _)) = &held
                            && (!sized || resource[0] != 1)
                        {
                            is_texture = true;
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let first = crate::resource::first_mip(desc);
                            let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                            placed_len = len;
                            let mapped = timed(1, || crate::texture::mapped_bytes(address as *const u8, len as usize));
                            if mapped == 0 {
                                HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                                outcome(slot_outcome::AWAY);
                                if crate::descriptor::host::tex_skip() || desc_fast {
                                    let away_state = rest(0, || host.texture_slot_gone_state(index));
                                    let can_park = away_state != crate::descriptor::host::AwayState::Counting
                                        && (address == 0 || host.texture_slot_in_spans_exclusively(index));
                                    tells.tell(index, write, if can_park {
                                        Told::ParkAway(frame, most, address == 0)
                                    } else {
                                        Told::Later(frame, most)
                                    });
                                } else {
                                    rest(0, || host.texture_slot_gone(index));
                                    tells.tell(index, write, Told::Later(frame, most));
                                }
                                return Ok(None);
                            }
                            rest(0, || host.texture_slot_here(index));
                            there = Some(mapped);
                            if mapped < len {
                                if mapped <= rest(0, || host.texture_slot_mapped(index)) {
                                    HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                                    outcome(slot_outcome::NO_MORE);
                                    tells.tell(index, write, Told::Later(frame, most));
                                    return Ok(None);
                                }
                                if !crate::texture::committed(address as *const u8, 1) {
                                    HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                                }
                                partly = Some(mapped);
                            }
                            shown_lower = check_partly_clamp(list, &held, sized, partly);
                        }
                        if sized
                            && let Some((view @ View::Shader(..), _)) = &held
                        {
                            match heap.handle(index).and_then(|handle| crate::descriptor::shader_view_snapshot(handle, view)) {
                                None => {
                                    outcome(slot_outcome::NOTHING);
                                    tells.tell(index, write, Told::Later(frame, most));
                                    return Ok(None);
                                }
                                Some(crate::resource::ShaderViewLooks::Buffer) => {}
                                Some(crate::resource::ShaderViewLooks::HostFilled) => {
                                    outcome(slot_outcome::NOTHING);
                                    HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                                    tells.tell(index, write, Told::Done(None));
                                    return Ok(None);
                                }
                                Some(crate::resource::ShaderViewLooks::Texture(bytes)) => {
                                    is_texture = true;
                                    placed_len = bytes.unwrap_or(1);
                                }
                            }
                        } else if let Some((View::Shader(object, _), _)) = held
                            && crate::resource::buffer_bytes(object as This).is_none()
                            && !crate::resource::title_fills(object as This)
                        {
                            outcome(slot_outcome::NOTHING);
                            HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                            tells.tell(index, write, Told::Done(None));
                            return Ok(None);
                        }
                    }

                    if is_texture
                        && crate::resource::reserve_refuses_with(
                            *memory,
                            placed_len,
                            || {
                                pre_made_from.unwrap_or_else(|| {
                                    heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle))
                                }) || view_already_has_copy(&held, existing_copy.as_ref())
                            },
                            || reserve_new_bytes_for_view(&held, placed_len),
                        )
                    {
                        let small = small_enabled
                            && *small_made < SMALL_PER_PASS
                            && crate::resource::small_room(*memory)
                            && rest(1, || match &held {
                                Some((View::Shader(object, _), _)) => crate::resource::make_small(*object as This),
                                Some((View::Placed(false, resource, desc), _)) if resource[0] != 1 => {
                                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                    crate::resource::texture_at(address, resource)
                                        .is_some_and(crate::resource::make_small)
                                }
                                _ => false,
                            });
                        if small {
                            pressure_upload = true;
                            *small_made += 1;
                        } else {
                            *refused += 1;
                            outcome(slot_outcome::HELD);
                            if let Some(handle) = heap.handle(index) {
                                rest(0, || host.texture_slot_release_other_on_full(index, handle));
                            }
                            if sweep_on_full() {
                                request_idle_reclaim();
                            }
                            if full_card_pass() {
                                tells.tell(index, write, Told::Held(frame + most));
                                if *refused > 1024 {
                                    return Err(true);
                                }
                            } else {
                                tells.tell(index, write, Told::Later(frame, most));
                                if *refused > 256 {
                                    return Err(true);
                                }
                            }
                            return Ok(None);
                        }
                    }
                    if !pressure_upload && !*room && is_texture {
                        let made = pre_made_from.unwrap_or_else(|| {
                            rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)))
                        });
                        let covers = made || view_already_has_copy(&held, existing_copy.as_ref());
                        let has_its_texture = reupload_when_full() && covers;
                        if !has_its_texture {
                            let reserve = placed_len;
                            let ask_pool = match (&held, *memory) {
                                (Some((View::Placed(false, resource, desc), _)), Some([budget, used, ..]))
                                    if crate::pool::small_apart_active() =>
                                {
                                    Some(move |check_margin: bool| {
                                        let first = crate::resource::first_mip(desc);
                                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                        crate::resource::first_upload_pool_answer(resource, address, first, reserve, budget, used, check_margin)
                                    })
                                }
                                _ => None,
                            };
                            let (allowed, fit) = rest(6, || crate::resource::room_for_first_upload(*memory, reserve, ask_pool));
                            first_upload = allowed && first_upload_reserve(reserve, *memory, reserve, fit);
                            let small = !first_upload
                                && small_enabled
                                && *small_made < SMALL_PER_PASS
                                && crate::resource::small_room(*memory)
                                && rest(1, || match &held {
                                    Some((View::Shader(object, _), _)) => crate::resource::make_small(*object as This),
                                    Some((View::Placed(false, resource, desc), _)) if resource[0] != 1 => {
                                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                        crate::resource::texture_at(address, resource).is_some_and(crate::resource::make_small)
                                    }
                                    _ => false,
                                });
                            if small {
                                pressure_upload = true;
                                *small_made += 1;
                            } else if !first_upload {
                                *refused += 1;
                                outcome(slot_outcome::HELD);
                                if let Some(handle) = heap.handle(index) {
                                    rest(0, || host.texture_slot_release_other_on_full(index, handle));
                                }
                                if full_card_pass() {
                                    tells.tell(index, write, Told::Held(frame + most));
                                    if *refused > 1024 {
                                        return Err(true);
                                    }
                                } else if *refused > 256 {
                                    return Err(true);
                                }
                                return Ok(None);
                            }
                            let n = if first_upload { HEAP_TEXTURES_FIRST_FULL.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
                            if n == 1 || n > 0 && n.is_multiple_of(250) {
                                tracing::info!(
                                    so_far = n,
                                    slot = index,
                                    bytes = reserve,
                                    "a first host texture was admitted just over the room line (black face fix)"
                                );
                            }
                        } else {
                            let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                            if n == 1 || n.is_multiple_of(500) {
                                tracing::info!(
                                    so_far = n,
                                    slot = index,
                                    "a texture already on the card is brought up to date although the card has no room for new ones"
                                );
                            }
                        }
                    }

                    if !rest(6, || crate::residency::admit_texture_pass(required)) {
                        *served = false;
                        return Err(true);
                    }
                    let shows_other = pre_shows_other.unwrap_or_else(|| {
                        crate::resource::held_only()
                            && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)))
                    });
                    let late = !shows_other
                        && crate::descriptor::host::show_after()
                        && !pre_made_from.unwrap_or_else(|| {
                            rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)))
                        });
                    let (held_view, upload_key) = timed(6, || {
                        if shows_other || late {
                            (held, held_key)
                        } else {
                            (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                        }
                    });
                    let view = held_view.as_ref().map(|(view, _)| view);
                    let at_once = |nothing: bool, mirrors: &mut Vec<(u32, u64, u8)>| {
                        if late && let Some(handle) = heap.handle(index) {
                            HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                            if mt {
                                mirrors.push((index, handle, u8::from(nothing)));
                            } else {
                                shown(0, || {
                                    let _ = host.mirror(index, handle, true);
                                });
                            }
                        }
                    };
                    let (resource, first) = if precheck_meta
                        && (shows_other || late)
                        && let Some(res_addr) = existing_res
                    {
                        crate::resource::note_used_if_superseded(res_addr as This);
                        let first = match view {
                            Some(View::Placed(false, _, desc)) => {
                                let mip = crate::resource::first_mip(desc);
                                crate::resource::want_level(res_addr as This, mip);
                                mip
                            }
                            _ => 0,
                        };
                        (res_addr as This, first)
                    } else {
                        let placed = timed(6, || view.and_then(crate::descriptor::host::placed_texture));
                        if crate::residency::upload_refused() {
                            *served = false;
                            return Err(true);
                        }
                        let resource = match placed.as_ref().or(view) {
                            Some(&View::Shader(resource, _)) => resource as This,
                            _ => {
                                let skip_empty_mirror = desc_fast
                                    && view.is_none()
                                    && host.shows_none(index)
                                    && !host.is_spanned(index)
                                    && !host.is_buffered(index);
                                if !skip_empty_mirror {
                                    at_once(true, deferred_mirrors);
                                }
                                outcome(slot_outcome::NOTHING);
                                HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                                tells.tell(index, write, Told::Done(None));
                                return Ok(None);
                            }
                        };
                        let first = match (&placed, view) {
                            (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        (resource, first)
                    };
                    // A view over a texture the host copied into takes its levels
                    // from it first (`VICTORY_PLACED_COPIED=1`, `VICTORY_TEXPAR=1`).
                    crate::texture::seed_pending(list, resource);
                    let (texture, title_fills) = if let Some(ref copy) = existing_copy {
                        (Some(&copy.texture), copy.flags() & 0x7 == 0)
                    } else {
                        let Ok(texture) = timed(5, || crate::resource::host_resource_for_upload(resource)) else {
                            *served = false;
                            return Err(true);
                        };
                        if crate::residency::upload_refused() {
                            *served = false;
                            return Err(true);
                        }
                        let tf = rest(6, || texture.is_some_and(crate::texture::title_written));
                        (texture, tf)
                    };
                    if !title_fills {
                        at_once(true, deferred_mirrors);
                        outcome(slot_outcome::NOTHING);
                        HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                        tells.tell(index, write, Told::Done(None));
                        return Ok(None);
                    }
                    let seen_dup = seen_resources.contains(&(resource as usize));
                    seen_resources.push(resource as usize);
                    let tabled = if let Some(t) = pre_tabled
                        && !seen_dup
                    {
                        t
                    } else {
                        rest(6, || crate::texture::is_staged(resource))
                    };
                    let same = if tabled {
                        false
                    } else if let Some((pre_serial, pre_is_same)) = pre_same
                        && !seen_dup
                        && existing_copy
                            .as_ref()
                            .map_or_else(|| crate::resource::made_copy(resource).is_some_and(|c| c.serial == pre_serial), |c| c.serial == pre_serial)
                    {
                        pre_is_same
                    } else {
                        timed(2, || crate::texture::unchanged(resource, first))
                    };
                    if same {
                        HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::SAME);
                        if shows_other && let Some(handle) = heap.handle(index) {
                            if mt {
                                deferred_mirrors.push((index, handle, 2));
                            } else {
                                shown(2, || {
                                    let _ = host.mirror(index, handle, true);
                                });
                            }
                        }
                        if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                            if let Some(handle) = heap.handle(index) {
                                shown(1, || host.texture_slot_show_after(list, index, handle, upload_key));
                            }
                        } else {
                            at_once(false, deferred_mirrors);
                        }
                        if let Some(sl) = shown_lower.take() {
                            defer_partly_expand(list, sl);
                        }
                        let again = partly.map(|mapped| (frame + 1, mapped));
                        let mem_print = if again.is_none() && recheck_on {
                            if let Some((at, len, print)) = pre_print
                                && !seen_dup
                                && crate::texture::title_span(resource, first) == Some((at, len))
                            {
                                Some((at, len, print))
                            } else {
                                rest(2, || {
                                    crate::texture::title_span(resource, first)
                                        .map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                                })
                            }
                        } else {
                            None
                        };
                        tells.tell(index, write, match mem_print {
                            Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                            None => Told::Done(again),
                        });
                        return Ok(None);
                    }

                    // If eligible for parallel staging batching, return an `UploadEntry` to batch with
                    // subsequent uploads in this wave; otherwise finish uploading serially right now.
                    let host_wrote_now = pre_host_wrote.unwrap_or_else(|| crate::texture::host_wrote(resource as usize));
                    let aliased_now = pre_aliased.unwrap_or_else(|| crate::resource::is_aliased(resource));
                    if allow_batch
                        && !tabled
                        && *room
                        && !first_upload
                        && !pressure_upload
                        && !host_wrote_now
                        && !aliased_now
                        && let Some(copy) = existing_copy.clone().or_else(|| crate::resource::made_copy(resource))
                    {
                        let will_try_ahead = late && crate::pool::fresh(&copy.texture);
                        let effective_first = if will_try_ahead || crate::resource::held_only() { first } else { 0 };
                        return Ok(Some(UploadEntry {
                            index,
                            write,
                            again_in,
                            recheck_changed: None,
                            is_placed: false,
                            held: held_view,
                            upload_key,
                            resource,
                            copy,
                            first,
                            effective_first,
                            there,
                            partly,
                            shown_lower,
                            shows_other,
                            late,
                            first_upload,
                            pressure_upload,
                            pre_print: if seen_dup { None } else { pre_print },
                            already_counted_taken: true,
                            pre_show_later: None,
                        }));
                    }

                    // Flush any deferred `Nothing`/`Same` mirrors before recording an upload.
                    flush_mirrors(deferred_mirrors);

                    // Direct single-slot upload path (identical to serial loop).
                    let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                        rest(3, || {
                            crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                        })
                    } else {
                        None
                    };
                    if let Some(ahead) = &ahead {
                        use crate::texture::ahead::Taken;
                        let (Taken::New(job) | Taken::Known(job)) = ahead;
                        rest(3, || {
                            if let Some(handle) = heap.handle(index) {
                                host.texture_slot_show_ahead(job, index, handle, upload_key);
                            }
                            if let Some((texture, from, address)) = shown_lower.take() {
                                job.then(move || {
                                    crate::resource::show_whole_from(texture as This, from);
                                    PARTLY_CLAMPED[1].fetch_add(1, Ordering::Relaxed);
                                    crate::descriptor::host::levels_changed(address);
                                });
                            }
                            if let Taken::New(job) = ahead {
                                crate::texture::ahead::send(job);
                            }
                        });
                    }
                    if ahead.is_none() && crate::residency::upload_refused() {
                        *served = false;
                        return Err(true);
                    }
                    let late = late && ahead.is_none();
                    let _ = crate::residency::take_staging_deferred();
                    let mut upload_recorded = ahead.is_some();
                    if let Some(view) = view
                        && ahead.is_none()
                    {
                        let was_listed = crate::texture::upload_listed(list, resource, first);
                        crate::texture::UPLOAD_STAGED.set(false);
                        crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                        timed(3, || readable(list, sampled.kind, view));
                        crate::texture::PICKING.set(None);
                        upload_recorded = texture_pass_upload_recorded(
                            was_listed,
                            crate::texture::UPLOAD_STAGED.get(),
                            resource,
                        );
                    }
                    if ahead.is_none()
                        && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
                    {
                        *served = false;
                        return Err(true);
                    }
                    if !upload_recorded && (shows_other || late) {
                        tells.tell(index, write, Told::Later(frame, most));
                        return Ok(None);
                    }
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || host.texture_slot_flip(list, index, handle, upload_key));
                    }
                    if late && let Some(handle) = heap.handle(index) {
                        shown(1, || host.texture_slot_show_after(list, index, handle, upload_key));
                    }
                    #[cfg(feature = "diagnostics")]
                    if crate::book::on()
                        && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
                    {
                        use windows::core::Interface;
                        let raw = texture.as_raw() as usize;
                        let asked = crate::host::submissions();
                        list.defer_host(move || {
                            let (started, finished) = crate::host::submissions();
                            crate::book::note(raw, || {
                                format!(
                                    "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                                    crate::host::now_ms() as f64 / 1e3
                                )
                            });
                        });
                    }
                    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !GONE.load(Ordering::Relaxed)
                        && let Some(why) = rest(6, crate::descriptor::host::device_removed)
                    {
                        GONE.store(true, Ordering::Relaxed);
                        let text: String = format!("{view:?}").chars().take(300).collect();
                        tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                        crate::host::log_removal_context();
                        return Err(false);
                    }
                    let (bytes, whole) = rest(5, || crate::texture::staged(resource, there.is_none())).unwrap_or((0, true));
                    let again = match partly {
                        Some(mapped) => Some((frame + 1, mapped)),
                        None => (!whole).then_some((frame + 120, 0)),
                    };
                    if again.is_some() {
                        HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(sl) = shown_lower.take() {
                        defer_partly_expand(list, sl);
                    }
                    if tabled {
                        HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::TABLED);
                        tells.tell(index, write, Told::Done(again));
                        return Ok(None);
                    }
                    outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
                    let staged_fingerprint = if again.is_none() && recheck_on {
                        let mem = crate::texture::staged_memory(resource);
                        if let Some((at, len, print)) = pre_print
                            && !seen_dup
                            && mem == Some((at, len))
                        {
                            Some((at, len, print))
                        } else {
                            rest(2, || mem.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len))))
                        }
                    } else {
                        None
                    };
                    rest(6, || crate::texture::unstage(resource));
                    spent.fetch_add(bytes, Ordering::Relaxed);
                    *since_asked += bytes;
                    if first_upload || ((*room || pressure_upload) && *since_asked >= 32 << 20) {
                        *since_asked = 0;
                        if pressure_upload || first_upload_fresh() || crate::resource::keep_free_bytes() > 0 {
                            (*memory, *room) = rest(6, || {
                                let current = crate::host::host().and_then(|h| h.video_memory());
                                (current, crate::resource::room(current))
                            });
                        } else {
                            *room = rest(6, || crate::resource::room(crate::host::host().and_then(|h| h.video_memory())));
                        }
                    }
                    HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
                    HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, match staged_fingerprint {
                        Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                        None => Told::Done(again),
                    });
                    Ok(None)
                };

                // Look ahead to decide whether a parallel staging sub-batch is worthwhile for slot `i`.
                let more_likely = room
                    && pre_wave.likely_upload(i)
                    && pre_wave.any_likely_upload_after(i);

                let (slot_i, ready_i) = pre_wave.take_slot(i);
                let first_entry = match commit_slot(
                    i,
                    slot_i,
                    ready_i,
                    more_likely,
                    &mut memory,
                    &mut room,
                    &mut since_asked,
                    &mut refused,
                    &mut small_made,
                    &mut tells,
                    seen_resources,
                    &mut deferred_mirrors,
                    &mut served,
                ) {
                    Ok(None) => {
                        i += 1;
                        continue;
                    }
                    Ok(Some(entry)) => entry,
                    Err(true) => break 'waves,
                    Err(false) => {
                        flush_mirrors(&mut deferred_mirrors);
                        tells.flush();
                        return false;
                    }
                };
                // Flush any deferred `Nothing`/`Same` mirrors before entering the upload batch.
                flush_mirrors(&mut deferred_mirrors);

                // Collect a sub-batch of upload slots in `i..stop` so Phase 2b builds their
                // detached `Staging` buffers in parallel while keeping Phase 3 strictly ordered.
                pending.clear();
                jobs.clear();
                batch_resources.clear();
                let mut est_bytes = crate::resource::texture_memory(first_entry.resource)
                    .and_then(|(_, d)| crate::resource::texture_layout(&d))
                    .map_or(0, |t| t.planes[0].layout.bytes_from(first_entry.effective_first));
                batch_resources.push(first_entry.resource as usize);
                jobs.push(StageJob {
                    resource: first_entry.resource as usize,
                    copy: first_entry.copy.clone(),
                    first: first_entry.effective_first,
                    picking: Some(first_entry.there.filter(|_| first_entry.partly.is_none()).unwrap_or(u64::MAX)),
                    baking: false,
                });
                pending.push(PendingSlot::Upload(Box::new(first_entry), 0));

                let mut j = i + 1;
                let mut batch_hit_time = false;
                while j < pre_wave.len() && jobs.len() < par::UPLOAD_BATCH {
                    let at_time = batch_safe && began.elapsed() > span;
                    let byte_capped = spent.load(Ordering::Relaxed).saturating_add(est_bytes) >= bytes_at_most
                        || since_asked.saturating_add(est_bytes) >= 32 << 20;
                    if texpar_batch_stop_collect(batch_safe, at_time, byte_capped) {
                        if at_time {
                            batch_hit_time = true;
                        }
                        break;
                    }
                    if !pre_wave.likely_upload(j) {
                        pending.push(PendingSlot::Deferred(j));
                        j += 1;
                        continue;
                    }
                    // Inspect `pre_wave[j]` without mutating it until accepted into the batch.
                    let candidate = {
                        let Some(ready) = pre_wave.ready_ref(j) else {
                            break;
                        };
                        let (index, write) = wave_due[j];
                        let (is_placed, placed_len, there) = match &ready.placed {
                            Some(p) if p.mapped < p.placed_len => break, // partly mapped -> handle serially
                            Some(p) => (true, p.placed_len, Some(p.mapped)),
                            None => {
                                let len = match ready.shader {
                                    Some(PreShader::SizedTexture(b)) => b,
                                    _ => 1,
                                };
                                (false, len, None)
                            }
                        };
                        let is_tex = is_placed
                            || !sized
                            || matches!(ready.shader, Some(PreShader::SizedTexture(_)));
                        if is_tex
                            && crate::resource::reserve_refuses_with(
                                memory,
                                placed_len,
                                || {
                                    ready.pre_made_from.unwrap_or_else(|| {
                                        heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle))
                                    }) || view_already_has_copy(&ready.held, ready.existing_copy.as_ref())
                                },
                                || reserve_new_bytes_for_view(&ready.held, placed_len),
                            )
                        {
                            break;
                        }
                        if !rest(6, || crate::residency::admit_texture_pass(required)) {
                            break;
                        }
                        let shows_other = ready.pre_shows_other.unwrap_or_else(|| {
                            crate::resource::held_only()
                                && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)))
                        });
                        let late = !shows_other
                            && crate::descriptor::host::show_after()
                            && !ready.pre_made_from.unwrap_or_else(|| {
                                rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)))
                            });
                        if !shows_other && !late {
                            // Avoid calling `host.mirror` before earlier batch slots finish.
                            break;
                        }
                        let view = ready.held.as_ref().map(|(v, _)| v);
                        let (resource, first) = if precheck_meta
                            && let Some(res_addr) = ready.existing_res
                        {
                            crate::resource::note_used_if_superseded(res_addr as This);
                            let first = match view {
                                Some(View::Placed(false, _, desc)) => {
                                    let mip = crate::resource::first_mip(desc);
                                    crate::resource::want_level(res_addr as This, mip);
                                    mip
                                }
                                _ => 0,
                            };
                            (res_addr as This, first)
                        } else {
                            let placed = timed(6, || view.and_then(crate::descriptor::host::placed_texture));
                            if crate::residency::upload_refused() {
                                break;
                            }
                            let resource = match placed.as_ref().or(view) {
                                Some(&View::Shader(res, _)) => res as This,
                                _ => break,
                            };
                            let first = match (&placed, view) {
                                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                                _ => 0,
                            };
                            (resource, first)
                        };
                        let host_wrote_j =
                            ready.pre_host_wrote.unwrap_or_else(|| crate::texture::host_wrote(resource as usize));
                        let aliased_j = ready.pre_aliased.unwrap_or_else(|| crate::resource::is_aliased(resource));
                        if batch_resources.contains(&(resource as usize))
                            || host_wrote_j
                            || aliased_j
                            || crate::texture::has_seed_pending(resource)
                        {
                            break;
                        }
                        let copy = if let Some(ref existing) = ready.existing_copy {
                            if existing.flags() & 0x7 != 0 {
                                break;
                            }
                            existing.clone()
                        } else {
                            let Ok(texture) = timed(5, || crate::resource::host_resource_for_upload(resource)) else {
                                break;
                            };
                            if crate::residency::upload_refused() {
                                break;
                            }
                            if !rest(6, || texture.is_some_and(crate::texture::title_written)) {
                                break;
                            }
                            let Some(copy) = crate::resource::made_copy(resource) else {
                                break;
                            };
                            copy
                        };
                        let seen_dup = seen_resources.contains(&(resource as usize));
                        let staged_j = if let Some(t) = ready.pre_tabled
                            && !seen_dup
                        {
                            t
                        } else {
                            rest(6, || crate::texture::is_staged(resource))
                        };
                        if staged_j {
                            break;
                        }
                        let same = if let Some((pre_serial, pre_is_same)) = ready.pre_same
                            && !seen_dup
                            && copy.serial == pre_serial
                        {
                            pre_is_same
                        } else {
                            timed(2, || crate::texture::unchanged(resource, first))
                        };
                        if same {
                            break;
                        }
                        let will_try_ahead = late && crate::pool::fresh(&copy.texture);
                        let effective_first = if will_try_ahead || crate::resource::held_only() { first } else { 0 };
                        let add_bytes = crate::resource::texture_memory(resource)
                            .and_then(|(_, d)| crate::resource::texture_layout(&d))
                            .map_or(placed_len, |t| t.planes[0].layout.bytes_from(effective_first));
                        (
                            index,
                            write,
                            is_placed,
                            resource,
                            copy,
                            first,
                            effective_first,
                            there,
                            shows_other,
                            late,
                            seen_dup,
                            add_bytes,
                        )
                    };
                    let (
                        index,
                        write,
                        is_placed,
                        resource,
                        copy,
                        first,
                        effective_first,
                        there,
                        shows_other,
                        late,
                        seen_dup,
                        add_bytes,
                    ) = candidate;
                    let ready = pre_wave.take_ready(j);
                    // A previously partly-clamped placed texture whose pages
                    // have now finished mapping (`partly == None`) may enter
                    // this sub-batch: check `partly_clamp` so it unclamps back
                    // toward mip 0 once this upload finishes on the GPU.
                    let shown_lower = if is_placed {
                        check_partly_clamp(list, &ready.held, sized, None)
                    } else {
                        None
                    };
                    let again_in = if ready.recheck_changed.is_some() && recheck_soon() {
                        1
                    } else {
                        RECHECK_FRAMES[0]
                    };
                    seen_resources.push(resource as usize);
                    batch_resources.push(resource as usize);
                    est_bytes = est_bytes.saturating_add(add_bytes);
                    let job_idx = jobs.len();
                    jobs.push(StageJob {
                        resource: resource as usize,
                        copy: copy.clone(),
                        first: effective_first,
                        picking: Some(there.unwrap_or(u64::MAX)),
                        baking: false,
                    });
                    pending.push(PendingSlot::Upload(
                        Box::new(UploadEntry {
                            index,
                            write,
                            again_in,
                            recheck_changed: ready.recheck_changed,
                            is_placed,
                            held: ready.held,
                            upload_key: ready.held_key,
                            resource,
                            copy,
                            first,
                            effective_first,
                            there,
                            partly: None,
                            shown_lower,
                            shows_other,
                            late,
                            first_upload: false,
                            pressure_upload: false,
                            pre_print: if seen_dup { None } else { ready.pre_print },
                            already_counted_taken: false,
                            pre_show_later: None,
                        }),
                        job_idx,
                    ));
                    j += 1;
                }

                // Phase 2b: build detached `Staging` buffers for `jobs` in parallel.
                let (mut stage_outs, stg_wall_ns) = par::prepare_staging_batch(jobs.as_slice(), threads);
                HEAP_TEXTURE_NANOS[3].fetch_add(stg_wall_ns, Ordering::Relaxed);

                // Phase 2c (`VICTORY_TEXPAR_MT`): prepare neutral `show_later` descriptors
                // in parallel for the verified non-deferred `late` prefix while safely
                // inside `span` (at least 1 ms headroom so no slot past `at_time` is touched).
                if mt
                    && jobs.len() >= 2
                    && span.saturating_sub(began.elapsed()) >= std::time::Duration::from_millis(1)
                {
                    let mut late_positions: Vec<usize> = Vec::with_capacity(jobs.len());
                    let mut late_items: Vec<(u32, u64, Option<u64>)> = Vec::with_capacity(jobs.len());
                    for (p_idx, item) in pending.iter().enumerate() {
                        if let PendingSlot::Upload(entry, job_idx) = item {
                            if stage_outs[*job_idx].deferred || stage_outs[*job_idx].staging.is_none() {
                                break;
                            }
                            if entry.late
                                && let Some(handle) = heap.handle(entry.index)
                            {
                                late_positions.push(p_idx);
                                late_items.push((entry.index, handle, entry.upload_key));
                            }
                        }
                    }
                    if late_items.len() >= 2 {
                        let (flags, sl_ns) = par::parallel_show_later_batch(host, &late_items, threads);
                        HEAP_TEXTURE_REST[4].fetch_add(sl_ns, Ordering::Relaxed);
                        HEAP_TEXTURE_SHOWN[1].fetch_add(sl_ns, Ordering::Relaxed);
                        for (p_idx, shown_ok) in late_positions.into_iter().zip(flags) {
                            if let PendingSlot::Upload(entry, _) = &mut pending[p_idx] {
                                entry.pre_show_later = Some(shown_ok);
                            }
                        }
                    }
                }

                // Phase 3: strictly ordered serial publish of `pending` (slots `i..j`).
                let mut hit_cap_in_batch: Option<bool> = None;
                for item in pending.drain(..) {
                    match item {
                        PendingSlot::Deferred(slot_idx) => {
                            let at_time = began.elapsed() > span;
                            let byte_capped = spent.load(Ordering::Relaxed) >= bytes_at_most;
                            if at_time || byte_capped {
                                if batch_safe {
                                    // Leave this deferred slot due in `TEXTURE_QUEUE` without
                                    // breaking out of `pending` while already-allocated
                                    // `PendingSlot::Upload` entries still remain in this sub-batch.
                                    hit_cap_in_batch.get_or_insert(at_time);
                                    continue;
                                }
                                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                                served = false;
                                break 'waves;
                            }
                            let (pre_s, pre_r) = pre_wave.take_slot(slot_idx);
                            match commit_slot(
                                slot_idx,
                                pre_s,
                                pre_r,
                                false,
                                &mut memory,
                                &mut room,
                                &mut since_asked,
                                &mut refused,
                                &mut small_made,
                                &mut tells,
                                seen_resources,
                                &mut deferred_mirrors,
                                &mut served,
                            ) {
                                Ok(None) => {}
                                Ok(Some(_)) => unreachable!("allow_batch is false"),
                                Err(true) => break 'waves,
                                Err(false) => {
                                    flush_mirrors(&mut deferred_mirrors);
                                    tells.flush();
                                    return false;
                                }
                            }
                        }
                        PendingSlot::Upload(mut entry, job_idx) => {
                            flush_mirrors(&mut deferred_mirrors);
                            if !entry.already_counted_taken {
                                let at_time = began.elapsed() > span;
                                let byte_capped = spent.load(Ordering::Relaxed) >= bytes_at_most;
                                if texpar_batch_abort_staged_upload(batch_safe, at_time, byte_capped) {
                                    HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                                    served = false;
                                    break 'waves;
                                }
                                if batch_safe && (at_time || byte_capped) {
                                    hit_cap_in_batch.get_or_insert(at_time);
                                }
                                outcome(slot_outcome::TAKEN);
                                if let Some((at, len, looks, uploaded)) = entry.recheck_changed {
                                    emit_recheck_changed(entry.index, at, len, looks, uploaded);
                                }
                                if entry.is_placed {
                                    rest(0, || host.texture_slot_here(entry.index));
                                }
                            }
                            let stage_out = std::mem::replace(
                                &mut stage_outs[job_idx],
                                par::StageOut { staging: None, deferred: false },
                            );
                            let mut installed = false;
                            let mut raced_tabled = false;
                            if !stage_out.deferred
                                && let Some(stg) = stage_out.staging
                            {
                                installed = crate::texture::install_prepared_staging(
                                    entry.resource,
                                    &entry.copy,
                                    entry.effective_first,
                                    stg,
                                );
                                if !installed {
                                    raced_tabled = true;
                                }
                            }
                            let view = entry.held.as_ref().map(|(v, _)| v);
                            let texture = Some(&entry.copy.texture);
                            let ahead = if entry.late && !raced_tabled && crate::pool::fresh(&entry.copy.texture) {
                                rest(3, || {
                                    crate::texture::ahead::take(
                                        entry.resource,
                                        entry.first,
                                        entry.there.filter(|_| entry.partly.is_none()).unwrap_or(u64::MAX),
                                    )
                                })
                            } else {
                                None
                            };
                            if let Some(ahead) = &ahead {
                                use crate::texture::ahead::Taken;
                                let (Taken::New(job) | Taken::Known(job)) = ahead;
                                rest(3, || {
                                    if let Some(handle) = heap.handle(entry.index) {
                                        match entry.pre_show_later {
                                            Some(true) => host.texture_slot_show_ahead_after_later(
                                                job,
                                                entry.index,
                                                handle,
                                                entry.upload_key,
                                            ),
                                            Some(false) => {}
                                            None => host.texture_slot_show_ahead(
                                                job,
                                                entry.index,
                                                handle,
                                                entry.upload_key,
                                            ),
                                        }
                                    }
                                    if let Some((texture, from, address)) = entry.shown_lower.take() {
                                        job.then(move || {
                                            crate::resource::show_whole_from(texture as This, from);
                                            PARTLY_CLAMPED[1].fetch_add(1, Ordering::Relaxed);
                                            crate::descriptor::host::levels_changed(address);
                                        });
                                    }
                                    if let Taken::New(job) = ahead {
                                        crate::texture::ahead::send(job);
                                    }
                                });
                            }
                            if ahead.is_none() && crate::residency::upload_refused() {
                                if installed {
                                    crate::texture::unstage(entry.resource);
                                }
                                served = false;
                                break 'waves;
                            }
                            let late = entry.late && ahead.is_none();
                            let _ = crate::residency::take_staging_deferred();
                            let mut upload_recorded = ahead.is_some();
                            if ahead.is_none() && stage_out.deferred {
                                crate::residency::note_staging_deferred();
                            } else if let Some(view) = view
                                && ahead.is_none()
                            {
                                let was_listed = crate::texture::upload_listed(list, entry.resource, entry.first);
                                crate::texture::UPLOAD_STAGED.set(false);
                                crate::texture::PICKING.set(Some(
                                    entry.there.filter(|_| entry.partly.is_none()).unwrap_or(u64::MAX),
                                ));
                                timed(3, || readable(list, sampled.kind, view));
                                crate::texture::PICKING.set(None);
                                let staged_now = crate::texture::UPLOAD_STAGED.get();
                                if installed && !staged_now {
                                    crate::texture::unstage(entry.resource);
                                }
                                upload_recorded = texture_pass_upload_recorded(
                                    was_listed,
                                    staged_now,
                                    entry.resource,
                                );
                            }
                            if ahead.is_none()
                                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
                            {
                                if installed {
                                    crate::texture::unstage(entry.resource);
                                }
                                served = false;
                                break 'waves;
                            }
                            if !upload_recorded && (entry.shows_other || late) {
                                tells.tell(entry.index, entry.write, Told::Later(frame, most));
                                continue;
                            }
                            if entry.shows_other && let Some(handle) = heap.handle(entry.index) {
                                shown(2, || host.texture_slot_flip(list, entry.index, handle, entry.upload_key));
                            }
                            if late && let Some(handle) = heap.handle(entry.index) {
                                match entry.pre_show_later {
                                    Some(true) => shown(1, || {
                                        host.texture_slot_flip_after_later(list, entry.index, handle, entry.upload_key);
                                    }),
                                    Some(false) => {}
                                    None => shown(1, || {
                                        host.texture_slot_show_after(list, entry.index, handle, entry.upload_key);
                                    }),
                                }
                            }
                            #[cfg(feature = "diagnostics")]
                            if crate::book::on()
                                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
                            {
                                use windows::core::Interface;
                                let raw = texture.as_raw() as usize;
                                let asked = crate::host::submissions();
                                let slot_index = entry.index;
                                list.defer_host(move || {
                                    let (started, finished) = crate::host::submissions();
                                    crate::book::note(raw, || {
                                        format!(
                                            "; upload for slot {slot_index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                                            crate::host::now_ms() as f64 / 1e3
                                        )
                                    });
                                });
                            }
                            let _ = texture;
                            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                            if !GONE.load(Ordering::Relaxed)
                                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
                            {
                                GONE.store(true, Ordering::Relaxed);
                                let text: String = format!("{view:?}").chars().take(300).collect();
                                tracing::error!(why, slot = entry.index, "the host device went while textures picked by index were made ready; last: {text}");
                                crate::host::log_removal_context();
                                tells.flush();
                                return false;
                            }
                            let (bytes, whole) =
                                rest(5, || crate::texture::staged(entry.resource, entry.there.is_none())).unwrap_or((0, true));
                            let again = match entry.partly {
                                Some(mapped) => Some((frame + 1, mapped)),
                                None => (!whole).then_some((frame + 120, 0)),
                            };
                            if again.is_some() {
                                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
                            }
                            if let Some(sl) = entry.shown_lower.take() {
                                defer_partly_expand(list, sl);
                            }
                            if raced_tabled {
                                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                                outcome(slot_outcome::TABLED);
                                tells.tell(entry.index, entry.write, Told::Done(again));
                                continue;
                            }
                            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
                            let staged_fingerprint = if again.is_none() && recheck_on {
                                let mem = crate::texture::staged_memory(entry.resource);
                                if let Some((at, len, print)) = entry.pre_print
                                    && mem == Some((at, len))
                                {
                                    Some((at, len, print))
                                } else {
                                    rest(2, || mem.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len))))
                                }
                            } else {
                                None
                            };
                            rest(6, || crate::texture::unstage(entry.resource));
                            spent.fetch_add(bytes, Ordering::Relaxed);
                            since_asked += bytes;
                            if entry.first_upload || ((room || entry.pressure_upload) && since_asked >= 32 << 20) {
                                since_asked = 0;
                                if entry.pressure_upload || first_upload_fresh() || crate::resource::keep_free_bytes() > 0 {
                                    (memory, room) = rest(6, || {
                                        let current = crate::host::host().and_then(|h| h.video_memory());
                                        (current, crate::resource::room(current))
                                    });
                                } else {
                                    room = rest(6, || crate::resource::room(crate::host::host().and_then(|h| h.video_memory())));
                                }
                            }
                            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
                            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
                            tells.tell(entry.index, entry.write, match staged_fingerprint {
                                Some((at, len, print)) => Told::Recheck(frame + entry.again_in, (at, len), print, 0, frame),
                                None => Told::Done(again),
                            });
                        }
                    }
                }
                if batch_safe
                    && let Some(at_time) = hit_cap_in_batch.or_else(|| batch_hit_time.then_some(true))
                {
                    HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                    served = false;
                    break 'waves;
                }
                i = j;
            }
            flush_mirrors(&mut deferred_mirrors);
            pos = end;
        }
        flush_mirrors(&mut deferred_mirrors);
        tells.flush();
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            if crate::pm4_fast::on() {
                if let Some(fast) = self.fast.as_deref() {
                    fast.bank(true).for_each_active(|slot, entry| match entry {
                        crate::pm4_fast::ActiveRoot::View(a) => {
                            let _ = write!(text, " {slot}=view {a:#x}");
                            match crate::shadow::extent(a) {
                                Some((start, len)) => {
                                    let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                                }
                                None => text.push_str(" in no buffer"),
                            }
                        }
                        crate::pm4_fast::ActiveRoot::Constants(v) => {
                            let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                        }
                        crate::pm4_fast::ActiveRoot::Table(a) => {
                            let _ = write!(text, " {slot}=table {a:#x}");
                        }
                    });
                }
            } else {
                for (slot, root) in self.compute.iter().enumerate() {
                    match root {
                        Root::None => {}
                        Root::Table(a) => {
                            let _ = write!(text, " {slot}=table {a:#x}");
                        }
                        Root::Constants(v) => {
                            let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                        }
                        Root::View(a) => {
                            let _ = write!(text, " {slot}=view {a:#x}");
                            match crate::shadow::extent(*a) {
                                Some((start, len)) => {
                                    let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                                }
                                None => text.push_str(" in no buffer"),
                            }
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        // VICTORY_SCATTER_UNDER_WATER=1: the in-scattering pass only under water (`pipeline::scatter`), decided from
        // the title pipeline before its host pipeline is looked up: above water that is neither made nor waited for here.
        if !crate::pipeline::scatter::goes(crate::pipeline::water_role(self.pipeline as This)) {
            // Counted as when its pipeline was left out at creation (no host pipeline).
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if self.sky_miss_left_out(p) {
            if !self.seed_left_out_miss(list, p, false) {
                self.fast_clear_left_out_miss(list, p);
            }
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
                self.compute_root_args.clear();
            }
        }
        note_defrag(p, Some(u64::from(x) * u64::from(y) * u64::from(z)));
        if crate::hwrt::requested()
            && let Some(s) = p.stages.first()
        {
            crate::hwrt::note_dispatch(&s.translated().host.ray_queries);
        }
        list.card_kind(crate::host::card_times::Kind::Dispatch, 0);
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        list.note_buffer_write();
        self.buffers_written();
        note_dispatch(p);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && ![x, y, z].contains(&0)
        {
            let handled = if role == crate::ambient::Role::Miss {
                self.maybe_fast_clamp_miss(list, p, false)
            } else {
                false
            };
            if !handled && crate::ambient::on() && self.ambient(list, p, role) {
                self.invalidate_compute_host();
            }
        }
    }

    /// Which surfaces a dispatch of the reflections' miss program (`CS_RayMiss`) is of: its first
    /// root constant (`crate::ambient::MISS_OPAQUE`, `MISS_ALPHA`, then water's); `u32::MAX` if unknown.
    fn miss_layer(&self, p: &HostPipeline) -> u32 {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| self.root_constants(true, u.slot).and_then(|c| c.first().copied()))
            .unwrap_or(u32::MAX)
    }

    /// Whether this dispatch of `p` is the reflections' miss program for opaque or transparent
    /// surfaces, which is left out when ray tracing is off (`VICTORY_RAYMISS_KEEP=1`: run always,
    /// `0`: never). With real ray tracing active (`crate::pipeline::rays_found()`), a ray that
    /// reaches it missed for real so it runs automatically (fixes black windows/glass sky,
    /// Darner PR #309 `bc39df5` by `cafe`).
    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        if crate::pm4_fast::on() && !p.meta.is_ray_miss {
            return false;
        }
        static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        if p.stages.first().and_then(|s| s.shader.ambient) != Some(crate::ambient::Role::Miss) {
            return false;
        }
        let layer = self.miss_layer(p);
        if !matches!(layer, crate::ambient::MISS_OPAQUE | crate::ambient::MISS_ALPHA) {
            return false;
        }
        let asked = *ASKED.get_or_init(|| std::env::var_os("VICTORY_RAYMISS_KEEP").map(|v| v != "0"));
        if layer == crate::ambient::MISS_ALPHA && asked != Some(false) && crate::reflect_fast::alpha_keep_cap().is_some()
        {
            return false;
        }
        !asked.unwrap_or_else(crate::pipeline::rays_found)
    }

    /// Finds the 2D `R11G11B10_FLOAT` reflection UAV (`u31`) bound for a
    /// `CS_RayMiss` dispatch without running `self.tables()`.
    fn find_miss_uav(&self, p: &HostPipeline) -> Option<(usize, u32)> {
        let t = p.stages.first().map(|s| s.translated())?;
        let lookup = |(slot, offset): (u8, u32)| -> Option<(usize, u32)> {
            t.used.iter().find(|u| {
                u.kind == ResourceType::Uav
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(table) = self.root_table(true, slot) else {
                return None;
            };
            let (view, _refs) = crate::descriptor::view_held(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let View::Unordered(resource, _, uav_desc) = view else {
                return None;
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: live resource.
            let desc = unsafe { host.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Format.0 != 26 {
                return None;
            }
            let mip_slice = uav_desc.map_or(0, |w| if w[1] == 4 { w[4] } else { 0 });
            Some((resource, mip_slice))
        };
        lookup(crate::ambient::MISS_LIGHT).or_else(|| {
            t.used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table)
                .find_map(|u| lookup((u.slot, u.table_offset_dwords)))
        })
    }

    /// Returns a shader-visible GPU UAV handle for `u31` inside the title's
    /// ALREADY-BOUND view descriptor heap, avoiding `SetDescriptorHeaps` GPU
    /// Wait-For-Idle pipeline drains. Falls back to `None` if no view heap or
    /// dynamic slot is immediately available (never blocks on `settle_for_fence`).
    fn miss_uav_gpu_handle(
        &mut self,
        list: &HostList,
        resource: This,
        mip_slice: u32,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        if crate::pm4_fast::on()
            || should_follow_host_list(
                crate::root_args::gfx_skip_on(),
                crate::hwrt::requested(),
                crate::flicker_diag::state_sync_fix(),
            )
        {
            self.follow_host_list(list);
        }
        let heaps = self.heaps;
        let (title_heap_ptr, host_heap) = heaps.into_iter().filter(|&h| h != 0).find_map(|h| {
            let th = crate::descriptor::heap(h as This);
            (!th.samplers()).then(|| th.host().map(|hh| (h, hh))).flatten()
        })?;
        let tex = crate::resource::host_resource(resource)?;
        // SAFETY: live resource.
        let desc = unsafe { tex.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.Format.0 != 26
            || desc.SampleDesc.Count != 1
            || !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            || desc.Width == 0
            || desc.Height == 0
            || mip_slice >= u32::from(desc.MipLevels)
        {
            return None;
        }
        // No-op when the title's heaps are already bound on `list` -> 0 GPU WFI!
        self.ensure_heaps(list);
        let heap_id = host_heap.id();
        let tex_raw = tex.as_raw() as usize;
        if let Some(&(_, _, _, _, _, index)) = self.clear_uav_slots.iter().find(|&&(h, id, tr, fmt, mip, _)| {
            h == title_heap_ptr && id == heap_id && tr == tex_raw && fmt == desc.Format.0 && mip == mip_slice
        }) {
            return Some(host_heap.gpu_handle(index));
        }
        let index = host_heap.dynamic(1)?;
        self.dynamic.push((title_heap_ptr, heap_id, index, 1));
        host_heap.uav_2d_at(index, tex, desc.Format, mip_slice);
        self.clear_uav_slots
            .push((title_heap_ptr, heap_id, tex_raw, desc.Format.0, mip_slice, index));
        Some(host_heap.gpu_handle(index))
    }

    /// Updates cached command-list binding state according to `effect` from
    /// `reflect_fast::clear_u31` / `clamp_u31`.
    fn apply_reflect_effect(&mut self, effect: crate::reflect_fast::ClearEffect) {
        use crate::reflect_fast::ClearEffect;
        match effect {
            ClearEffect::None | ClearEffect::Preserved => {}
            ClearEffect::ComputeState => {
                self.invalidate_compute_host();
            }
            ClearEffect::HeapChanged => {
                self.host_heaps = [0; 2];
                self.host_heaps_set = false;
                self.host_roots = [0; 2];
                self.host_pipeline = 0;
                self.root_args.clear();
                self.compute_root_args.clear();
                if let Some(fast) = &mut self.fast {
                    fast.invalidate_host_list_state();
                }
            }
        }
    }

    /// Zero-FPS-loss, zero-heap-switch wipe / room / upper-hemisphere env fill
    /// of `u31` in place of a skipped `CS_RayMiss` (`VICTORY_REFLECT_FAST_CLEAR`).
    fn fast_clear_left_out_miss(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if crate::reflect_fast::fast_clear_mode() == crate::reflect_fast::FastClearMode::Off {
            return false;
        }
        let Some((resource, mip_slice)) = self.find_miss_uav(p) else {
            return false;
        };
        unsettle_indirect(list);
        let in_heap_gpu = self.miss_uav_gpu_handle(list, resource as This, mip_slice);
        let effect = crate::reflect_fast::clear_u31(list, resource as This, mip_slice, in_heap_gpu);
        self.apply_reflect_effect(effect);
        effect != crate::reflect_fast::ClearEffect::None
    }

    /// Optional 1-load room-luminance clamp of `u31` after native `CS_RayMiss`
    /// (`MISS_ALPHA` under `VICTORY_REFLECT_ALPHA_KEEP`, or `MISS_WATER` under
    /// `VICTORY_REFLECT_WATER_CLAMP`). Returns `true` if handled.
    fn maybe_fast_clamp_miss(&mut self, list: &HostList, p: &HostPipeline, indirect: bool) -> bool {
        let layer = self.miss_layer(p);
        let (cap, is_water) = if layer == crate::ambient::MISS_ALPHA
            && let Some(cap) = crate::reflect_fast::alpha_keep_cap()
        {
            (cap, false)
        } else if layer == crate::ambient::MISS_WATER
            && let Some(cap) = crate::reflect_fast::water_clamp_cap()
        {
            (cap, true)
        } else {
            return false;
        };
        if cap > 0.0 {
            if indirect {
                unsettle_indirect(list);
            }
            if let Some((resource, mip_slice)) = self.find_miss_uav(p) {
                let in_heap_gpu = self.miss_uav_gpu_handle(list, resource as This, mip_slice);
                let effect = crate::reflect_fast::clamp_u31(
                    list,
                    resource as This,
                    mip_slice,
                    cap,
                    is_water,
                    in_heap_gpu,
                );
                self.apply_reflect_effect(effect);
            }
        }
        true
    }

    /// `VICTORY_REFLECT_MISS_SEED=1` (or `opaque`): when `CS_RayMiss` for
    /// opaque/alpha surfaces is left out (`sky_miss_left_out`), seed the
    /// reflection UAV (`u31`) with the room-light directional estimate
    /// (`sky = 0`) instead of leaving previous frames' stale bytes for
    /// `CS_TemporalResolve2`.
    fn seed_left_out_miss(&mut self, list: &HostList, p: &HostPipeline, indirect: bool) -> bool {
        let mode = crate::ambient::reflect_miss_seed();
        if mode == crate::ambient::MissSeed::Off
            || !crate::ambient::on()
            || !crate::ambient::miss_seed_covers(mode, self.miss_layer(p))
        {
            return false;
        }
        let Some(stage) = p.stages.first() else {
            return false;
        };
        if indirect {
            unsettle_indirect(list);
        }
        if crate::pm4_fast::on()
            || should_follow_host_list(
                crate::root_args::gfx_skip_on(),
                crate::hwrt::requested(),
                crate::flicker_diag::state_sync_fix(),
            )
        {
            self.follow_host_list(list);
        }
        self.ensure_heaps(list);
        if self.batch.as_ref().is_some_and(|b| b.keep.is_some()) {
            self.clear_batch();
        }
        let t = stage.translated();
        STORES.set(false);
        MARKED.set(false);
        let made = self.tables(list, &t.tables, true);
        STORES.set(true);
        if made.iter().any(|m| m.1 == u32::MAX) {
            once!("a reflection seed whose descriptor table found no free slots is skipped");
            return false;
        }
        self.ambient_tables.clear();
        self.ambient_tables.extend(made.iter().copied());
        let ran = self.ambient_with(list, p, crate::ambient::Role::Miss, true);
        if ran {
            self.invalidate_compute_host();
            once!("VICTORY_REFLECT_MISS_SEED: seeding reflection UAV in place of left-out CS_RayMiss");
        }
        ran
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&mut self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        self.ambient_with(list, p, role, false)
    }

    fn ambient_with(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        role: crate::ambient::Role,
        seed: bool,
    ) -> bool {
        use crate::ambient::{
            AIR, ALPHA, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, REFLECT_FLOAT,
            REFLECT_PACKED, Role, Views,
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it).
        let layer = match role {
            Role::Miss => self.miss_layer(p),
            _ => 0,
        };
        // The alpha layer only with VICTORY_AMBIENT_SPECULAR_ALPHA=1: its pixels
        // are of transparent surfaces (glass, foam, wakes on water) and the
        // depth read is the opaque one behind them; outdoors on water that is
        // the bottom, the reflected direction is wrong and the estimate dark
        // (play session 2026-11-27: dark patches on the water around a boat).
        // On again by default (2026-11-27): those dark patches were water tiles the tile
        // list had dropped (`VICTORY_LOOPS_WAVE`), not this; without it glass in a dark room
        // mirrors the bright sky (run fix2, spectacles 75 s into the opening). `=0`: off.
        static ALPHA_TOO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let alpha_too = *ALPHA_TOO.get_or_init(|| {
            !std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0")
        });
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE || (alpha_too && layer == crate::ambient::MISS_ALPHA))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        // The title resources of the shader views found, by their handle: the
        // depth the pass reads is made readable before it runs (it may still
        // be in the depth-read state the title's draws left it in).
        let found_views = std::cell::RefCell::new(Vec::new());
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let table = self.root_table(true, slot)?;
            // A view of a texture the title placed in its memory is a placed
            // record; its host texture is the one placed_texture names (run
            // final-3: the miss program's depth and most of its textures).
            let (view, refs) = crate::descriptor::view_held(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let handle = heap.gpu_handle((start + offset * 4) / 32);
            if kind == ResourceType::Srv {
                found_views.borrow_mut().push((handle.ptr, resource, refs));
            }
            Some((desc, handle))
        };
        if role == Role::Reflect {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT,
            };
            let fits_2d = |d: &D3D12_RESOURCE_DESC, fmt| {
                d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    && d.Format == fmt
                    && d.DepthOrArraySize == 1
                    && d.SampleDesc.Count == 1
                    && d.Width >= 160
                    && d.Height >= 90
            };
            let mut ran = false;
            if let Some((desc, handle)) = entry(ResourceType::Uav, REFLECT_PACKED)
                && fits_2d(&desc, DXGI_FORMAT_R32_UINT)
            {
                let size = [desc.Width as u32, desc.Height];
                ran |= crate::ambient::clamp_reflect_after(
                    list,
                    &Views { image: handle, depth: handle, size, slices: 1, depth_size: size },
                    true,
                );
            }
            if let Some((desc, handle)) = entry(ResourceType::Uav, REFLECT_FLOAT)
                && fits_2d(&desc, DXGI_FORMAT_R11G11B10_FLOAT)
            {
                let size = [desc.Width as u32, desc.Height];
                ran |= crate::ambient::clamp_reflect_after(
                    list,
                    &Views { image: handle, depth: handle, size, slices: 1, depth_size: size },
                    false,
                );
            }
            return ran;
        }
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Alpha => ALPHA,
            Role::Reflect => unreachable!(),
            Role::Miss => MISS_LIGHT,
        };
        // Variants of the miss program bind the rays' image and the depth at
        // other places of their tables than the one found first (run
        // final-1: 416 of 472 dispatches had "other tables"): where the
        // usual place has none, the first table entry of that kind that
        // fits (a 2D R11G11B10 image; a 2D 32-bit depth at least its size).
        // A depth-stencil texture's view of its stencil plane (formats
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of plane
        // 1) is no depth: the estimate made of it puts every point far away
        // with its normal to the camera (flat floors). Seen in the capture
        // haze2: after the _ReflectiveCaustics variant 34fb51b8a0312e82 the
        // place (0,464) named #6481's stencil plane.
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6; word 5 is
        // its levels, which run final-3 mistook for the plane.)
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(table) = self.root_table(true, slot) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            Role::Alpha => entry(ResourceType::Uav, at).filter(|(d, _)| {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
                };
                d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                    && matches!(d.Format, DXGI_FORMAT_R11G11B10_FLOAT | DXGI_FORMAT_R16G16B16A16_FLOAT)
            }),
            _ => entry(ResourceType::Uav, at),
        };
        // The optional neutral probe pass has no depth dependency. It has
        // its own root signature and must also work when real depth exists.
        let neutral_view = || {
            let Some(table) = self.root_table(true, at.0) else { return false };
            let Some(view) = crate::descriptor::view(table + u64::from(at.1) * 4) else { return false };
            match crate::descriptor::host::placed_texture(&view).unwrap_or(view) {
                View::Unordered(_, _, words) => crate::ambient::neutral_uav(words.as_ref()),
                _ => false,
            }
        };
        if role == Role::Resolve && crate::ambient::neutral_level().is_some() && neutral_view()
            && let Some((desc, handle)) = image.as_ref()
            && crate::ambient::neutral_after(list, role, desc, *handle)
        {
            return true;
        }
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _)| {
                    image.as_ref().is_some_and(|(i, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                let half = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                // The picture's depth: twice the rays' image each way (run
                // final-4: a looser match took another depth texture, which the
                // size check then refused, "another image").
                scan(ResourceType::Srv, &|d| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    depth_like(d)
                        && matches!(
                            d.Format,
                            DXGI_FORMAT_R32_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT
                                | DXGI_FORMAT_R32G8X24_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        )
                        && half.is_some_and(|(w, h)| {
                            d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                        })
                })
            })
            .or_else(|| {
                // In the opening's cutscenes the miss program's own places hold no depth of
                // the picture (its usual place a 1x1 texture; run loops1: no stand-in for 80 s,
                // reflections of the bright sky in dark rooms and on eyes). The picture's
                // depth is still in the frame's table, at a place this program does not read
                // (capture haze2: place 752 of table 0, the depth plane of the depth-stencil
                // target; place 448 its stencil plane). So: every place of that table, the
                // depth-stencil target's depth plane first, then any 32-bit depth of that size.
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                let (w, h) = image.as_ref().map(|(d, _)| (d.Width, d.Height))?;
                let table = self.root_table(true, 0)?;
                let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                    Some(m) => m.1,
                    None => self.user_value(true, 0, RootType::Table, 0),
                };
                let mut plain = None;
                for offset in (0..1600u32).step_by(8) {
                    let Some((view, refs)) = crate::descriptor::view_held(table + u64::from(offset) * 4) else { continue };
                    if stencil_view(Some(view.clone())) {
                        continue;
                    }
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(resource, _) = view else { continue };
                    let Some(host) = crate::resource::host_resource(resource as This) else { continue };
                    // SAFETY: a live resource.
                    let d = unsafe { host.GetDesc() };
                    let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Width.abs_diff(w * 2) <= 1
                        && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                    if !fits {
                        continue;
                    }
                    let found = (d, heap.gpu_handle((start + offset * 4) / 32));
                    found_views.borrow_mut().push((found.1.ptr, resource, refs));
                    match d.Format {
                        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                            static WIDE: AtomicU64 = AtomicU64::new(0);
                            if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                                tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                            }
                            return Some(found);
                        }
                        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(found),
                        _ => {}
                    }
                }
                plain
            }),
            Role::Radiance | Role::Air | Role::Alpha | Role::Reflect => image,
        };
        // The rays' image alone, for a miss program whose tables hold no depth
        // of the picture (`crate::ambient::without_depth`).
        let without_depth = |of: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE| {
            role == Role::Miss
                && of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && of.Format.0 == 26
                && crate::ambient::without_depth_with(
                    list,
                    &Views {
                        image,
                        depth: image,
                        size: [of.Width as u32, of.Height],
                        slices: 1,
                        depth_size: [of.Width as u32, of.Height],
                    },
                    seed,
                )
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            // With the image and no depth: the light around, without a
            // direction, if that is asked for.
            let bound = image.is_some_and(|(of, image)| without_depth(&of, image));
            if role == Role::Miss {
                crate::ambient::note_miss(if bound { MissNote::Bound } else { MissNote::NotReady });
                // Once per program: what its tables hold, so one run names
                // the place of the rays' image and of the depth.
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 16 && !seen.contains(&p.name) {
                    seen.push(p.name.clone());
                    let held: Vec<String> = t
                        .used
                        .iter()
                        .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                        .map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            match entry(u.kind, at) {
                                Some((d, _)) => format!(
                                    "{:?}{:?} {}x{} f{} dim{}{}",
                                    u.kind,
                                    at,
                                    d.Width,
                                    d.Height,
                                    d.Format.0,
                                    d.Dimension.0,
                                    if stencil_at(at) { " stencil" } else { "" }
                                ),
                                None => format!("{:?}{:?} -", u.kind, at),
                            }
                        })
                        .collect();
                    tracing::info!(program = %p.name, tables = %held.join("; "), "reflections stand-in: a miss program whose rays' image or depth was not found");
                }
            }
            return bound;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if matches!(role, Role::Resolve | Role::Reflect) { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        // The miss program's image is of half the picture's size, its depth
        // (32-bit) of the whole.
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != matches!(role, Role::Air | Role::Alpha) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            // The image is the rays', the depth found is not the picture's.
            if without_depth(&of, image) {
                crate::ambient::note_miss(MissNote::Bound);
                return true;
            }
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        // The depth the pass reads (Resolve and Miss; Radiance, Air, Alpha,
        // and Reflect read none): a shader resource, and still depth-read for
        // the title's draws that test it (D3D12 debug layer message 538
        // otherwise). A texture that is no depth target takes the shader
        // states only.
        let depth_title = found_views.borrow().iter().find(|(h, ..)| *h == depth.ptr).map(|&(_, r, _)| r);
        let dedup = seed || crate::ambient::fast();
        if let Some(resource) = depth_title {
            let state = if seen.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, resource as This, state);
            if ambient_invalidates_depth_cache(
                dedup || crate::ambient::indoor_bloom_fix(),
                crate::flicker_diag::state_sync_fix(),
            ) {
                // Depth was transitioned out of whatever `self.state_sync.last_depth_state`
                // cached (FoxHound `62c5d6cc0`, `readmet3xt-lab`); invalidate for ALL
                // ambient roles (including `Role::Resolve`, which runs every frame on RT-OFF).
                self.state_sync.last_depth_state = 0;
            }
        }
        let depth_key = depth_title.map(|r| (r, [seen.Width as u32, seen.Height]));
        let skip_gather = ambient_skip_gather(self.ambient_gathered, role, dedup, depth_key);
        let ran = crate::ambient::after_with(
            list,
            role,
            &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
                depth_size: [seen.Width as u32, seen.Height],
            },
            seed,
            skip_gather,
        );
        if ran {
            if role == Role::Radiance {
                self.ambient_gathered = None;
            } else if dedup && role == Role::Miss && !skip_gather {
                self.ambient_gathered = depth_key;
            }
        }
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(address) = self.root_view_addr(compute, slot) {
                    let host = crate::shadow::find(address, 1)
                        .map(|s| (s.gpu(address), s.left(address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| {
            let table = self.root_table(false, slot)?;
            crate::descriptor::view_held(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some((view, _refs)) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(table) = self.root_table(false, u.slot) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((view, _refs)) = entry(0, MATERIALS)
            && let Some((base, len)) = crate::descriptor::host::buffer_range(&view)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(words) = self.root_constants(false, slot)
            && let Some(&at) = words.get(1)
            && let Some((view, _refs)) = entry(0, GLOBAL)
            && let Some((base, len)) = crate::descriptor::host::buffer_range(&view)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view_held)
                    .is_some_and(|(view, _refs)| crate::descriptor::host::is_texture_view(&view));
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view_held);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref().map(|(view, _)| view))
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&mut self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        self.host_dyn.invalidate_scissors();
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        } else if let Some(fast) = &mut self.fast {
            fast.host_ff_valid &= !crate::pm4_fast::FF_SCISSORS;
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        list.trace_draw();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let p = if crate::pm4_fast::on() {
            #[cfg(feature = "diagnostics")]
            if crate::pipeline::is_skipped(self.pipeline as This) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                dropped(self.pipeline);
                return;
            }
            crate::pipeline::host_pipeline(self.pipeline as This)
        } else {
            None
        };
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && if let Some(p) = p {
                self.prepare_for_pipeline(list, p, false, true)
            } else {
                !crate::pm4_fast::on() && self.prepare_for(list, false, true)
            }
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = p.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This)) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    list.card_kind(crate::host::card_times::Kind::DispatchMesh, 0);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(list, p.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This)));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(
        &self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        flusher: &mut Option<crate::descriptor::host::QueueFlusher<'static>>,
        heaps: Option<&BoundHeaps>,
    ) {
        let Some(table) = self.root_table(compute, u.slot) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = heaps.map_or_else(|| self.heap_of(handle), |h| h.heap_of(handle)) else {
            return;
        };
        let host = heaps
            .and_then(|h| {
                h.view
                    .filter(|&v| std::ptr::eq(v, heap))
                    .and(h.view_host)
            })
            .or_else(|| heap.host());
        let (Some(host), Some(index)) = (host, heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TableEntries, 1);
        // The same entry brought up to date in this list for the same
        // reader, with nothing changed in the list since: done already
        // (`VICTORY_TABLE_SAME=1`, ported from Darner `426f5764a`, `101Leafy`).
        let key: Option<SameEntry> = (table_same() && u.kind != ResourceType::Uav).then(|| {
            // SAFETY: a descriptor slot in title memory (`heap.index` verified).
            let record = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            let cast_gen = if crate::resource::alias_cast_on() {
                crate::resource::alias_cast_gen()
            } else {
                0
            };
            (handle, std::ptr::from_ref(heap) as usize, u.kind, record, TESTED_DEPTH.get().0, cast_gen)
        });
        if let Some(key) = &key
            && let Some(depth) = same_entry_lookup(list.epoch(), key)
        {
            if depth {
                TESTED_DEPTH.set((key.4, true));
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TableEntriesSame, 1);
            return;
        }
        let depth_before = TESTED_DEPTH.get();
        if key.is_some() {
            TESTED_DEPTH.set((depth_before.0, false));
        }
        let mirrored = if crate::descriptor::host::queue_snapshot() {
            if !flusher.as_ref().is_some_and(|f| f.same_host(host)) {
                *flusher = Some(crate::descriptor::host::QueueFlusher::new(host));
            }
            flusher.as_mut().expect("flusher initialized").mirror_tabled(index, handle)
        } else if crate::descriptor::desc_slot_fast() {
            host.mirror_tabled_fast(index, handle)
        } else {
            host.mirror(index, handle, true).map(|held| (held, false))
        };
        if let Some(((view, _refs), already_tabled)) = mirrored {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if !already_tabled {
                if crate::descriptor::host::is_texture_view(&view) {
                    host.texture_slot_tabled(index, true);
                } else {
                    host.slot_tabled(index);
                }
            }
            if let Some(key) = key {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                // (The epoch as it is now: what this entry changed itself it
                // need not do again.)
                same_entry_store(list.epoch(), key, depth);
            }
        } else if key.is_some() {
            TESTED_DEPTH.set(depth_before);
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        self.tables_inner(list, plan, compute, None)
    }

    fn tables_with_heaps(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        heaps: &BoundHeaps,
    ) -> Few<(u8, u32), 16> {
        self.tables_inner(list, plan, compute, Some(heaps))
    }

    fn tables_inner(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        heaps: Option<&BoundHeaps>,
    ) -> Few<(u8, u32), 16> {
        if plan.groups.is_empty() {
            return Few::default();
        }
        let pm4_fast = crate::pm4_fast::on();
        let mut fresh = [0u64; 4];
        let mut alias_conflict = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        let alias_cast_enabled = crate::resource::alias_cast_on();
        if alias_cast_enabled {
            let cur_gen = crate::resource::alias_cast_gen();
            if self.fresh_tables_cast_gen != cur_gen {
                self.fresh_tables.clear();
                if let Some(fast) = &mut self.fast {
                    fast.clear_fresh_mru();
                }
                self.fresh_tables_cast_gen = cur_gen;
            }
        }
        let alias_cast = alias_cast_enabled && crate::resource::has_castable_sources();
        // `VICTORY_ALIAS_CAST=1`: detect any *castable* `R32_UINT` source
        // texture written as RTV or UAV in this draw/dispatch so a same-draw
        // SRV of an `R9G9B9E5` alias over that same source falls back to an
        // uncast dynamic slot + `texture::alias` copy. Filtering to castable
        // sources avoids scanning 30k-50k SRVs/frame on normal draws (~99% of
        // RTs/UAVs are non-castable formats).
        let mut written_sources: Few<usize, 8> = Few::default();
        if alias_cast {
            if !compute {
                for &t in &self.targets {
                    if t != 0
                        && crate::resource::is_castable_alias_source(t as This)
                        && !written_sources.iter().any(|&w| w == t)
                    {
                        written_sources.push(t);
                    }
                }
            }
            for group in &plan.groups {
                if !group.has_uav && group.indexed.is_empty() {
                    continue;
                }
                let Some(table) = self.root_table(compute, group.slot) else {
                    continue;
                };
                if group.has_uav {
                    for u in &group.entries {
                        if u.kind != ResourceType::Uav {
                            continue;
                        }
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some((View::Unordered(res, ..), _)) = crate::descriptor::view_held(handle)
                            && crate::resource::is_castable_alias_source(res as This)
                            && !written_sources.iter().any(|&w| w == res)
                        {
                            written_sources.push(res);
                        }
                    }
                }
                if !group.indexed.is_empty()
                    && let Some(heap) = heaps.map_or_else(|| self.heap_of(table), |h| h.heap_of(table))
                {
                    for index in &group.indexed {
                        let constant = match heaps {
                            Some(h) => self.user_value_with_heaps(
                                h,
                                compute,
                                index.constant_slot,
                                RootType::Constants,
                                index.constant_dword,
                            ),
                            None => self.user_value(
                                compute,
                                index.constant_slot,
                                RootType::Constants,
                                index.constant_dword,
                            ),
                        };
                        let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                        let Some(handle) = table.checked_add(u64::from(k) * 32) else {
                            continue;
                        };
                        if heap.index(handle).is_none() {
                            continue;
                        }
                        if let Some((View::Unordered(res, ..), _)) = crate::descriptor::view_held(handle)
                            && crate::resource::is_castable_alias_source(res as This)
                            && !written_sources.iter().any(|&w| w == res)
                        {
                            written_sources.push(res);
                        }
                    }
                }
            }
        }
        for group in &plan.groups {
            let slot = group.slot;
            let mut has_conflict = false;
            if alias_cast
                && !written_sources.is_empty()
                && let Some(table) = self.root_table(compute, slot)
            {
                let view_conflicts_written = |handle: u64| -> bool {
                    if let Some((view, _)) = crate::descriptor::view_held(handle) {
                        let placed = crate::descriptor::host::placed_texture_cached(&view);
                        let v = placed.as_ref().unwrap_or(&view);
                        if let View::Shader(res, _) = v
                            && crate::resource::is_r9g9b9e5_placed(*res as This)
                            && let Some((src, _)) = crate::resource::alias_cast_source(*res as This)
                            && written_sources.iter().any(|&w| w == src.get() as usize)
                        {
                            return true;
                        }
                    }
                    false
                };
                for u in &group.entries {
                    if u.kind != ResourceType::Srv {
                        continue;
                    }
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if view_conflicts_written(handle) {
                        has_conflict = true;
                        break;
                    }
                }
                if !has_conflict
                    && !group.indexed.is_empty()
                    && let Some(heap) = heaps.map_or_else(|| self.heap_of(table), |h| h.heap_of(table))
                {
                    for index in &group.indexed {
                        let constant = match heaps {
                            Some(h) => self.user_value_with_heaps(
                                h,
                                compute,
                                index.constant_slot,
                                RootType::Constants,
                                index.constant_dword,
                            ),
                            None => self.user_value(
                                compute,
                                index.constant_slot,
                                RootType::Constants,
                                index.constant_dword,
                            ),
                        };
                        let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                        let Some(handle) = table.checked_add(u64::from(k) * 32) else {
                            continue;
                        };
                        if heap.index(handle).is_none() {
                            continue;
                        }
                        if view_conflicts_written(handle) {
                            has_conflict = true;
                            break;
                        }
                    }
                }
            }
            if has_conflict {
                alias_conflict[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                crate::texture::note_alias_cast_conflict();
            }
            let needs_snapshot = has_conflict
                || group.has_cbv
                || match self.root_table(compute, slot) {
                    Some(table) => heaps
                        .map_or_else(|| self.heap_of(table), |h| h.heap_of(table))
                        .is_some_and(|heap| {
                            let host = heaps
                                .and_then(|h| {
                                    h.view
                                        .filter(|&v| std::ptr::eq(v, heap))
                                        .and(h.view_host)
                                })
                                .or_else(|| heap.host());
                            host.is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                        }),
                    None => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        {
            let mut flusher: Option<crate::descriptor::host::QueueFlusher<'static>> = None;
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) {
                    self.table_entry(list, &group.entries[e], compute, &mut flusher, heaps);
                }
            }
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(table) = self.root_table(compute, slot) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = heaps.map_or_else(|| self.heap_of(table), |h| h.heap_of(table)) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heaps
                .and_then(|h| {
                    h.view
                        .filter(|&v| std::ptr::eq(v, heap))
                        .and(h.view_host)
                })
                .or_else(|| heap.host())
            else {
                continue;
            };
            let mut selected: Few<u32, 16> = Few::default();
            for index in &group.indexed {
                let constant = match heaps {
                    Some(h) => self.user_value_with_heaps(
                        h,
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    ),
                    None => self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    ),
                };
                // The shader adds i32 byte offsets and shifts by 5.
                selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
            }
            if selected.len() > 1 {
                selected.sort_unstable();
                selected.dedup();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let group_conflict = selected_slot(&alias_conflict, slot);
            // The table and what its entries hold (record words).
            let key = if crate::descriptor::desc_slot_fast() {
                // SAFETY: `table + k * 32 .. +12` verified inside `heap` above for `k in 0..n`.
                (table, n, unsafe { RecordHash::hash_table_fast(table, n) }, group_conflict)
            } else {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                (table, n, h.0, group_conflict)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = ReadyReader {
                plan: std::ptr::from_ref(plan) as usize,
                tested_depth: TESTED_DEPTH.get().0,
                direct_len: plan.direct.len() as u32,
                stores: STORES.get(),
                marked: MARKED.get(),
                depth: false,
            };
            let once = ready_once() && selected.is_empty() && !group.has_uav;
            if pm4_fast && once {
                let epoch = list.epoch();
                if let Some((first, depth)) = self.fast.as_deref().and_then(|f| {
                    f.lookup_fresh_mru(
                        key,
                        epoch,
                        reader.plan,
                        reader.tested_depth,
                        reader.direct_len,
                        reader.stores,
                        reader.marked,
                    )
                }) {
                    if depth {
                        TESTED_DEPTH.set((reader.tested_depth, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
            }
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let epoch = list.epoch();
                let found_ready = if once { known.find_ready(epoch, &reader) } else { None };
                if let Some(depth) = found_ready {
                    if depth {
                        TESTED_DEPTH.set((reader.tested_depth, true));
                    }
                    if pm4_fast {
                        self.fast
                            .get_or_insert_with(|| Box::new(crate::pm4_fast::FastDrawState::default()))
                            .store_fresh_mru(crate::pm4_fast::FreshMruEntry {
                                key,
                                first,
                                epoch,
                                plan: reader.plan,
                                tested_depth: reader.tested_depth,
                                direct_len: reader.direct_len,
                                stores: reader.stores,
                                marked: reader.marked,
                                depth,
                            });
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let prev_cast_read = ALLOW_ALIAS_CAST_READ.replace(!group_conflict);
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some((view, _refs)) = crate::descriptor::view_held(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for &k in selected.iter() {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some((view, _refs)) = crate::descriptor::view_held(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                ALLOW_ALIAS_CAST_READ.set(prev_cast_read);
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    known.note_ready(epoch, reader, depth);
                    if pm4_fast {
                        self.fast
                            .get_or_insert_with(|| Box::new(crate::pm4_fast::FastDrawState::default()))
                            .store_fresh_mru(crate::pm4_fast::FreshMruEntry {
                                key,
                                first,
                                epoch,
                                plan: reader.plan,
                                tested_depth: reader.tested_depth,
                                direct_len: reader.direct_len,
                                stores: reader.stores,
                                marked: reader.marked,
                                depth,
                            });
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(n)
            }) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(
                key,
                FreshTable { first, has_cbv: group.has_cbv, epoch: 0, ready: Vec::new() },
            );
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id(), first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            thread_local! {
                static TABLE_BATCH: std::cell::RefCell<crate::descriptor::host::TableBatch> = Default::default();
            }
            let fast_v2 = crate::shadow::list_fast_v2();
            let mut batch = (!fast_v2 && crate::asked_for!("VICTORY_DESC_BATCH"))
                .then(|| TABLE_BATCH.with(|slot| slot.take()));
            let mut copy_batch = fast_v2.then(|| crate::descriptor::host::CopyBatch::new(host.step()));
            let count = crate::cpu_counts::enabled();
            let mut table_counts = crate::cpu_counts::Table::default();
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if let Some(copy_batch) = copy_batch.as_mut()
                    && list_views
                    && !group_conflict
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                {
                    let slot_kind = group.entry(k).map(|u| u.kind);
                    let is_selected = slot_kind.is_none() && selected.binary_search(&k).is_ok();
                    let tested = TESTED_DEPTH.get();
                    if let Some(res) = host.make_listed_v2(
                        recording,
                        words,
                        index,
                        slot_kind,
                        is_selected,
                        list.epoch(),
                        tested.0,
                        copy_batch,
                        &mut table_counts,
                    ) {
                        if count { table_counts.listed += 1; }
                        let mut listed = res.listed;
                        let kind = slot_kind.or_else(|| is_selected.then_some(listed.kind).flatten());
                        if let Some((shadow, addr, len)) = res.placed_buf {
                            if let Some(kind) = kind {
                                readable_buffer(list, kind, &shadow, addr, len);
                            }
                            continue;
                        }
                        let was = (listed.ready, listed.tabled);
                        let mut staging_deferred = false;
                        if let Some(kind) = kind {
                            if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested.0 {
                                if listed.ready.2 {
                                    TESTED_DEPTH.set((tested.0, true));
                                }
                            } else if let Some((view, _refs)) = crate::descriptor::host::listed_view(recording, words) {
                                let _ = crate::residency::take_staging_deferred();
                                TESTED_DEPTH.set((tested.0, false));
                                readable(list, kind, &view);
                                let depth = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                staging_deferred = crate::residency::take_staging_deferred();
                                if kind == ResourceType::Srv && !staging_deferred {
                                    listed.ready = (list.epoch(), tested.0, depth);
                                }
                            }
                        }
                        if let Some(title) = title_first
                            && listed.texture
                            && (listed.tabled != Some((title + k, kind.is_some()))
                                || ((crate::descriptor::host::tabled_reread()
                                    || (crate::descriptor::host::tex_skip() && !staging_deferred))
                                    && kind.is_some()
                                    && host.texture_slot_queued(title + k)))
                        {
                            listed.tabled = Some((title + k, kind.is_some()));
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                        if !res.ready_updated_in_place && was != (listed.ready, listed.tabled) {
                            crate::descriptor::host::note_listed(recording, words, listed);
                        }
                        continue;
                    }
                } else if !fast_v2
                    && list_views
                    && !group_conflict
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(mut listed) = host.make_listed(recording, words, index, batch.as_mut(), &mut table_counts)
                {
                    if count { table_counts.listed += 1; }
                    let kind = group
                        .entry(k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    let mut staging_deferred = false;
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested.0 {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else if let Some((view, _refs)) = crate::descriptor::host::listed_view(recording, words) {
                            let _ = crate::residency::take_staging_deferred();
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, &view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            staging_deferred = crate::residency::take_staging_deferred();
                            if kind == ResourceType::Srv && !staging_deferred {
                                listed.ready = (list.epoch(), tested.0, depth);
                            }
                        }
                    }
                    // (Told once per record and recording; with
                    // `VICTORY_TABLED_REREAD=1` or `VICTORY_TEX_SKIP=1` also of
                    // a slot the queue holds again since: written after its first read.)
                    if let Some(title) = title_first
                        && listed.texture
                        && (listed.tabled != Some((title + k, kind.is_some()))
                            || ((crate::descriptor::host::tabled_reread()
                                || (crate::descriptor::host::tex_skip() && !staging_deferred))
                                && kind.is_some()
                                && host.texture_slot_queued(title + k)))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view_held(table + u64::from(k) * 32) {
                    // The null view `VICTORY_NULL_CBV=1` records: made null
                    // (`make_at` finds nothing to make and writes
                    // `null_for`), not a view of no bytes of scratch memory.
                    Some((view @ View::Constant(0, _), _refs)) if crate::asked_for!("VICTORY_NULL_CBV") => {
                        host.make_at(index, &view);
                    }
                    Some((View::Constant(address, size), _)) => {
                        if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                            host.constant_at(index, &buffer, gpu, size);
                            continue;
                        }
                        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        list.defer_constants(to, address as *const u8, size as usize, slot);
                        host.constant_at(index, &buffer, gpu, size);
                    }
                    Some((view, _refs)) => {
                        if group_conflict {
                            crate::descriptor::host::with_alias_cast_allowed(false, || {
                                host.make_at(index, &view);
                            });
                        } else {
                            host.make_at(index, &view);
                        }
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            if group_conflict {
                                let prev = ALLOW_ALIAS_CAST_READ.replace(false);
                                readable(list, kind, &view);
                                ALLOW_ALIAS_CAST_READ.set(prev);
                            } else {
                                readable(list, kind, &view);
                            }
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if let Some(mut copy_batch) = copy_batch {
                copy_batch.flush(&mut table_counts);
            }
            if let Some(mut batch) = batch {
                batch.flush(&mut table_counts);
                TABLE_BATCH.with(|slot| slot.replace(batch));
            }
            if count { table_counts.report(); }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.root_table(compute, u.slot)) {
                    (RootType::Table, Some(table)) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view_held(handle).as_ref().map(|(view, _)| view))
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// Captures the velocity-pass camera buffer for FSR 4 ML frame generation
    /// (ported from Darner GPL-3.0-or-later, originally Marvisak/VIctory PR #2751).
    /// No-op on NVIDIA cards and whenever FSR 4 ML is inactive.
    fn record_framegen_camera(&self, list: &HostList) {
        if !crate::streamline::fsr::ml_active() {
            return;
        }
        let Some(pipeline) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        // The fullscreen velocity pass verified in Marvisak/VIctory PR #2751.
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "4adcfeaa24ae6450")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "9ab96b7a002d6ac8")
        {
            return;
        }
        let Some(table) = self.root_table(false, 1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::streamline::fsr::camera::record(list, address, size, [viewport.Width, viewport.Height]);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        list.trace_draw();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let pm4_fast = crate::pm4_fast::on();
        let resolved = if pm4_fast {
            #[cfg(feature = "diagnostics")]
            if crate::pipeline::is_skipped(self.pipeline as This) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                dropped(self.pipeline);
                return;
            }
            crate::pipeline::host_pipeline(self.pipeline as This)
        } else {
            None
        };
        let ready = if pm4_fast {
            resolved.is_some_and(|p| self.prepare_for_pipeline(list, p, false, false))
        } else {
            self.prepare(list, false)
        };
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES
            && !if pm4_fast {
                resolved.is_some_and(|p| p.rects)
            } else {
                self.completes_rects()
            };
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                self.host_dyn.invalidate_viewports();
                viewports(list, &[viewport]);
            }
            list.card_kind(self.card_target, 0);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if frontend.is_some() {
                self.host_dyn.invalidate_viewports();
                viewports(list, &self.viewports);
            }
            if count == 3 && instances == 1 && crate::streamline::fsr::ml_active() {
                self.record_framegen_camera(list);
            }
            self.drew(list, if pm4_fast { resolved } else { crate::pipeline::host_pipeline(self.pipeline as This) });
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With a 1440p output (`VICTORY_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later).
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let table = self.root_table(false, 0)?;
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if let Some(fast) = &mut self.fast {
            fast.vb_bound_mask = 0;
            fast.vb_dirty = u32::MAX;
        }
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            self.host_dyn.invalidate_vb();
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        list.trace_draw();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        let pm4_fast = crate::pm4_fast::on();
        let resolved = if pm4_fast {
            #[cfg(feature = "diagnostics")]
            if crate::pipeline::is_skipped(self.pipeline as This) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                dropped(self.pipeline);
                return;
            }
            crate::pipeline::host_pipeline(self.pipeline as This)
        } else {
            None
        };
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES
            && !if pm4_fast {
                resolved.is_some_and(|p| p.rects)
            } else {
                self.completes_rects()
            };
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost
            && if pm4_fast {
                resolved.is_some_and(|p| self.prepare_for_pipeline(list, p, true, false))
            } else {
                self.prepare(list, true)
            };
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            list.card_kind(self.card_target, 0);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, if pm4_fast { resolved } else { crate::pipeline::host_pipeline(self.pipeline as This) });
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

/// Reference to an indirect clamp scratch buffer without COM `AddRef`/`Release`
/// churn on the `VICTORY_INDIRECT_HEAP_FAST=1` hot path.
enum BatchScratch {
    /// Borrowed from `State::batch` (only used when `keep.is_none()`, which
    /// `prepare`/`bind` never clears before `ExecuteIndirect`).
    Batch(usize),
    /// Borrowed from `State::window` (never cleared by `prepare`/`bind`).
    Window(usize),
    /// Owned COM reference (unbatched clamp, `keep.is_some()`, or `!fast`).
    Owned(ID3D12Resource),
}

impl BatchScratch {
    #[inline]
    fn raw(&self) -> usize {
        match self {
            Self::Batch(p) | Self::Window(p) => *p,
            Self::Owned(r) => r.as_raw() as usize,
        }
    }
}

impl State {
    #[inline]
    fn clear_batch(&mut self) {
        if let Some(mut batch) = self.batch.take()
            && let Some(spare) = batch.table.take_fast()
        {
            self.batch_table_spare = Some(spare);
        }
    }

    #[inline]
    fn unsettle_indirect(&mut self, list: &HostList, fast: bool) {
        if fast && !crate::indirect::merge::on() {
            let key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            if let Some((k, run)) = self.last_indirect.as_mut() {
                if *k == key {
                    run.settled = false;
                } else {
                    self.last_indirect = None;
                }
            }
            return;
        }
        unsettle_indirect(list);
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        if let Some(batch) = &mut self.batch && batches() >= 2 {
            batch.wrote = true;
        } else {
            self.clear_batch();
        }
    }

    fn end_kept_batch(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.keep.is_some()) {
            self.clear_batch();
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        let stores = if crate::pm4_fast::on() {
            p.is_none_or(|p| p.meta.has_stores)
        } else {
            p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
        };
        if stores {
            list.note_buffer_write();
            self.clear_batch();
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew,
    /// and any cached CBV descriptor table whose GPU-copied constant snapshot
    /// may have been overwritten is invalidated.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.clear_batch();
        self.fresh_tables.retain(|_, v| !v.has_cbv);
        if let Some(fast) = &mut self.fast {
            fast.clear_fresh_mru();
            fast.root_cbv_epoch = 0;
        }
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.state_sync.invalidate();
        if let Some(fast) = &mut self.fast {
            fast.targets_sync_epoch = 0;
            fast.depth_sync_epoch = 0;
        }
        if let Some(batch) = self.batch.as_mut().filter(|b| b.wrote) {
            if let Some(keep) = &mut batch.keep {
                keep.wait = true;
            } else {
                self.clear_batch();
            }
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]): the scratch
    /// buffer, the offset, the step between records there (a slot), and
    /// whether the pass of a new batch was recorded for it. `None` if it
    /// cannot be clamped in one.
    #[cfg(test)]
    fn batched_with(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        range: (u64, u64),
        kind: u32,
        batch_mode: u8,
        break_on_write: bool,
    ) -> Option<(ID3D12Resource, u64, u32, bool)> {
        let (scratch, at, slot, opened) = self.batched_inner(
            list,
            args,
            range,
            kind,
            batch_mode,
            break_on_write,
            crate::heap_marks::indirect_heap_fast(),
        )?;
        let resource = match scratch {
            BatchScratch::Batch(_) => self.batch.as_ref()?.scratch.clone(),
            BatchScratch::Window(_) => self.window.as_ref()?.scratch.clone(),
            BatchScratch::Owned(r) => r,
        };
        Some((resource, at, slot, opened))
    }

    fn batched_inner(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        (arguments, len): (u64, u64),
        kind: u32,
        batch_mode: u8,
        break_on_write: bool,
        fast: bool,
    ) -> Option<(BatchScratch, u64, u32, bool)> {
        const SLOT: u32 = crate::indirect::batch::SLOT;
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if fast {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            if self.batch_list != list_key {
                self.clear_batch();
                self.batch_list = list_key;
            }
        } else if crate::pm4_fast::on() {
            self.follow_host_list(list);
            let f = self.fast_mut();
            let batch_first = if f.host_batch_used {
                false
            } else {
                f.host_batch_used = true;
                list.first_use(BATCH_USE)
            };
            if batch_first {
                self.clear_batch();
            }
        } else if list.first_use(BATCH_USE) {
            self.clear_batch();
        }
        let keep = keep_batches();
        if self.batch.as_ref().is_some_and(|b| match &b.keep {
            Some(k) => !keep || list.epoch() != k.epoch || k.writes.touches(arguments, len),
            None => keep,
        }) {
            self.clear_batch();
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        // Port of Darner 4938c39 (kisekinopureya): end the batch before an
        // indirect execution whose argument range shaders since the batch
        // opened were declared to write, even without a title barrier.
        if break_on_write && batch_mode >= 2 && self.batch.is_some() && list.batch_written(arguments, len) {
            self.clear_batch();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some((at, need_wait, scratch)) = self.batch.as_mut().and_then(|b| {
            let at = b.table.place(id, offset, kind)?;
            let need_wait = b.keep.as_ref().is_some_and(|k| k.wait);
            let scratch = if fast && b.keep.is_none() {
                BatchScratch::Batch(b.scratch.as_raw() as usize)
            } else {
                BatchScratch::Owned(b.scratch.clone())
            };
            Some((at, need_wait, scratch))
        }) {
            if need_wait {
                self.unsettle_indirect(list, fast);
                // SAFETY: an open list, a global UAV barrier with no resource.
                unsafe { list.list.ResourceBarrier(&[crate::indirect::uav_barrier()]) };
                if let Some(b) = &mut self.batch {
                    if let Some(k) = &mut b.keep {
                        k.wait = false;
                    }
                    b.wrote = false;
                }
                BATCH_KEPT.fetch_add(1, Ordering::Relaxed);
            }
            return Some((scratch, at, SLOT, false));
        }
        self.clear_batch();
        // What is held back runs before the new batch's pass.
        self.unsettle_indirect(list, fast);
        let (mut table, scratch, hoisted) = if fast {
            let (recent, recent_len) = argument_copies_fast(args);
            crate::indirect::open_batch_fast(
                list,
                (id, &args.buffer),
                &recent[..recent_len],
                self.batch_table_spare.take(),
            )?
        } else {
            crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?
        };
        if measuring_batches(keep) {
            BATCH_RECORDED.fetch_add(1, Ordering::Relaxed);
        }
        if !hoisted {
            self.invalidate_compute_host();
        }
        let at = table.place(id, offset, kind)?;
        let keep_box = keep.then(|| Box::new(KeptBatch {
            writes: Default::default(),
            epoch: list.epoch(),
            wait: false,
        }));
        let ret = if fast && keep_box.is_none() {
            let raw = scratch.as_raw() as usize;
            self.batch = Some(Batch { table, scratch, wrote: false, keep: None });
            BatchScratch::Batch(raw)
        } else {
            self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, keep: keep_box });
            BatchScratch::Owned(scratch)
        };
        if break_on_write && batch_mode >= 2 {
            list.batch_opened();
        }
        Some((ret, at, SLOT, true))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, limited to
    /// `argument_bytes_left` in that resource, and the record count at
    /// `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        signature: (u32, u32, u32),
        arguments: (u64, u64),
        count: Option<u64>,
    ) -> bool {
        self.execute_indirect_mode(list, signature, arguments, count, crate::heap_marks::indirect_heap_fast())
    }

    fn execute_indirect_mode(
        &mut self,
        list: &HostList,
        signature: (u32, u32, u32),
        arguments: (u64, u64),
        count: Option<u64>,
        fast: bool,
    ) -> bool {
        // (`VICTORY_ROOT_ARG_SKIP=1`: when neither `VICTORY_INDIRECT_HEAP_FAST=1`
        // nor `VICTORY_STATE_DEDUP=1` is set, preserve the conservative clear
        // before and after. With either enabled, internal clamp/ambient passes
        // only bind compute root signatures/pipelines and 1-arg `ExecuteIndirect`
        // never modifies graphics root args, while `bind`/`prepare_for` already
        // clear on host-list, heap, or graphics root-signature change.)
        let keep_gfx = fast || crate::root_args::state_dedup_on();
        if !keep_gfx {
            self.root_args.clear();
            if let Some(f) = &mut self.fast {
                f.clear_root_args();
            }
        }
        let ran = self.execute_indirect_inner(list, signature, arguments, count, fast);
        if !keep_gfx {
            self.root_args.clear();
            if let Some(f) = &mut self.fast {
                f.clear_root_args();
            }
        }
        ran
    }

    fn execute_indirect_inner(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        (arguments, argument_bytes_left): (u64, u64),
        count: Option<u64>,
        fast: bool,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        let is_builder = crate::pipeline::is_builder(self.pipeline as This);
        if is_builder && !crate::pipeline::builder_runs() {
            return false;
        }
        // VICTORY_SCATTER_UNDER_WATER=1: the in-scattering pass only under water (`pipeline::scatter`), whatever the
        // kind (both programs are compute: only dispatches carry them), before the host pipeline is looked up.
        if !crate::pipeline::scatter::goes(crate::pipeline::water_role(self.pipeline as This)) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        if kind == DISPATCH && self.sky_miss_left_out(p) {
            if self.seed_left_out_miss(list, p, true) {
                return true;
            }
            if self.fast_clear_left_out_miss(list, p) {
                return true;
            }
            once!("reflections' miss program left out for opaque and transparent surfaces (VICTORY_RAYMISS_KEEP=1 runs it)");
            return false;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched_inner(list, &args, (arguments, len), kind, batches(), batch_break(), fast)
        } else {
            self.end_kept_batch();
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let pm4_fast = crate::pm4_fast::on();
        let offset = args.offset(arguments);
        let has_stores = if pm4_fast {
            p.meta.has_stores
        } else {
            p.stages.iter().any(|stage| stage.translated().stores)
        };
        let windowed = windows()
            && kind != DISPATCH
            && !(kind == MESH && crate::indirect::mesh_x11() == crate::indirect::MeshX11::Strict)
            && max == 1
            && count.is_none()
            && !has_stores;
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed {
            self.window = None;
        } else if fast {
            let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
            if self.window_list != list_key {
                self.window = None;
                self.window_list = list_key;
            }
        } else if pm4_fast {
            self.follow_host_list(list);
            let f = self.fast_mut();
            let window_first = if f.host_window_used {
                false
            } else {
                f.host_window_used = true;
                list.first_use(WINDOW_USE)
            };
            if window_first {
                self.window = None;
            }
        } else if list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| {
                let scratch = if fast {
                    BatchScratch::Window(w.scratch.as_raw() as usize)
                } else {
                    BatchScratch::Owned(w.scratch.clone())
                };
                (scratch, offset - w.base, w.step, false)
            });
        // The scratch buffer, the record's offset there, the step to the
        // next record there, and whether a clamp pass was recorded for it.
        let (bounded, at, step, clamped) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        let wanted = if w.records == 1 { 16 } else { w.records * 2 };
                        if !crate::list::indirect_range() {
                            // As before `VICTORY_INDIRECT_RANGE`: bounded by the shadow copy only.
                            if walks {
                                let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                                (step as u32, wanted.min(fit).max(1))
                            } else {
                                (stride, max)
                            }
                        } else {
                            let records = if walks {
                                indirect_window_records(step, args.left(arguments), argument_bytes_left, wanted)
                            } else {
                                0
                            };
                            if records >= 2 {
                                (step as u32, records)
                            } else {
                                (stride, max)
                            }
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0. What is held back runs before it.
                self.unsettle_indirect(list, fast);
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.invalidate_compute_host();
                if windowed {
                    let ret = if fast {
                        let raw = bounded.as_raw() as usize;
                        self.window = Some(Window {
                            copy: args.id(),
                            kind,
                            stride,
                            step,
                            base: offset,
                            records,
                            scratch: bounded,
                        });
                        BatchScratch::Window(raw)
                    } else {
                        self.window = Some(Window {
                            copy: args.id(),
                            kind,
                            stride,
                            step,
                            base: offset,
                            records,
                            scratch: bounded.clone(),
                        });
                        BatchScratch::Owned(bounded)
                    };
                    (ret, 0, step, true)
                } else {
                    self.window = None;
                    (BatchScratch::Owned(bounded), 0, step, true)
                }
            }
        };
        // Joined to the run before it, or weighed for the frame line
        // (`crate::indirect::merge`).
        use crate::indirect::merge;
        let list_key = (std::ptr::from_ref(list) as usize, list.recording_epoch());
        let call = merge::Call {
            calls: list.title_calls(),
            rebinds: self.rebinds(),
            kind,
            pipeline: p.pso.as_raw() as usize,
            single: max == 1 && count.is_none(),
            alone: is_builder || kind == MESH && mesh_test() == 2,
            clamped,
            epoch: list.epoch(),
            buffer: bounded.raw(),
            at,
            step,
        };
        let joining = merge::on();
        let (verdict, joined) = if fast && !joining {
            let run = self.last_indirect.as_mut().filter(|(k, _)| *k == list_key);
            let verdict = merge::verdict(run.as_ref().map(|(_, r)| r), &call);
            if let Some((_, r)) = run {
                r.settled = false;
            }
            (verdict, false)
        } else {
            let mut run = list.indirect_run();
            let verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &call);
            // One record more for the execution held back, recorded with a
            // signature of the run's step; this one's binding would be the
            // same as the run's.
            let joined = verdict == merge::Verdict::Joins
                && joining
                && match run.as_mut() {
                    Some((r, Some(held))) => match host_signature(kind, r.step) {
                        Some(signature) => {
                            if held.signature.as_raw() != signature.as_raw() {
                                held.signature = ID3D12CommandSignature::clone(signature);
                            }
                            r.join(&call, call.epoch);
                            true
                        }
                        None => false,
                    },
                    _ => false,
                };
            if !joined {
                // What is held back runs before this binding; a binding
                // that fails halfway leaves the list as no run's.
                list.record_held(&mut run);
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            (verdict, joined)
        };
        merge::count(verdict, joined);
        if !joined {
            let ran = match kind {
                DRAW | INDEXED => {
                    if pm4_fast {
                        self.prepare_for_pipeline(list, p, kind == INDEXED, false)
                    } else {
                        self.prepare(list, kind == INDEXED)
                    }
                }
                MESH => {
                    if pm4_fast {
                        self.prepare_for_pipeline(list, p, false, true)
                    } else {
                        self.prepare_for(list, false, true)
                    }
                }
                DISPATCH => {
                    let bound = self.bind(list, p, true);
                    if bound {
                        note_defrag(p, None);
                        if crate::hwrt::rt_shadow_fix()
                            && crate::hwrt::requested()
                            && let Some(s) = p.stages.first()
                        {
                            crate::hwrt::note_dispatch(&s.translated().host.ray_queries);
                        }
                    }
                    bound
                }
                _ => false,
            };
            if !ran {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
            });
            let epoch = list.epoch();
            if joining && call.single && !call.alone {
                let held_buf = match &bounded {
                    BatchScratch::Batch(_) => self.batch.as_ref().expect("unkept batch live").scratch.clone(),
                    BatchScratch::Window(_) => self.window.as_ref().expect("window live").scratch.clone(),
                    BatchScratch::Owned(r) => r.clone(),
                };
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&call, epoch),
                    Some(merge::Held {
                        signature: ID3D12CommandSignature::clone(signature),
                        buffer: held_buf,
                    }),
                ));
                list.hold_indirect();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                list.card_kind(crate::host::card_times::Kind::ExecuteIndirect, 0);
                {
                    let bounded_ref: &ID3D12Resource = match &bounded {
                        BatchScratch::Batch(_) => &self.batch.as_ref().expect("unkept batch stays live across bind").scratch,
                        BatchScratch::Window(_) => &self.window.as_ref().expect("window stays live across bind").scratch,
                        BatchScratch::Owned(r) => r,
                    };
                    // SAFETY: an open list with everything set; the scratch buffer and
                    // host copies are kept alive by the list, and the signature is cached.
                    unsafe {
                        list.list.ExecuteIndirect(
                            signature,
                            max,
                            bounded_ref,
                            at,
                            counter.as_ref().map(|(s, _)| &s.buffer),
                            counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                        )
                    };
                }
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                if fast && !joining {
                    match &mut self.last_indirect {
                        Some((k, r)) if *k == list_key && verdict == merge::Verdict::Joins => r.join(&call, epoch),
                        slot => *slot = Some((list_key, merge::Run::of(&call, epoch))),
                    }
                } else {
                    let mut run = list.indirect_run();
                    match run.as_mut() {
                        Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&call, epoch),
                        _ => *run = Some((merge::Run::of(&call, epoch), None)),
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == DISPATCH {
            list.note_buffer_write();
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`): the
        // execution held back is recorded first. (Not after one joined to
        // the run before: the tables noted are another program's.)
        if kind == DISPATCH
            && !joined
            && let Some(role @ crate::ambient::Role::Miss) = p.stages.first().and_then(|s| s.shader.ambient)
        {
            let handled = self.maybe_fast_clamp_miss(list, p, true);
            if !handled && crate::ambient::on() {
                self.unsettle_indirect(list, fast);
                if self.ambient(list, p, role) {
                    self.invalidate_compute_host();
                }
            }
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            note_dispatch(p);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Whether `State::prepare_for` / `State::bind` should check `HostList::recording_epoch`
/// and reset cached host PSO/root/heap state across list switches (`Darner 585394a`).
/// Active when `VICTORY_ROOT_ARG_SKIP=1`, `VICTORY_HW_RT=1`, or `VICTORY_STATE_SYNC_FIX=1`.
#[inline]
fn should_follow_host_list(root_args: bool, hw_rt: bool, state_sync: bool) -> bool {
    root_args || hw_rt || state_sync
}

/// Whether `State::ambient_with` should invalidate `state_sync.last_depth_state`
/// after transitioning `depth_title` to `DEPTH_READ | SHADER_RESOURCE` (applies
/// to `Role::Resolve` every frame on RT-OFF as well as `Role::Miss`).
#[inline]
fn ambient_invalidates_depth_cache(dedup: bool, state_sync: bool) -> bool {
    dedup || state_sync
}

/// Whether `Role::Miss` can reuse the ambient point grid already gathered from
/// `depth` earlier on this command list (e.g. `MISS_ALPHA` following
/// `MISS_OPAQUE`).
fn ambient_skip_gather(
    gathered: Option<(usize, [u32; 2])>,
    role: crate::ambient::Role,
    dedup: bool,
    depth: Option<(usize, [u32; 2])>,
) -> bool {
    dedup && role == crate::ambient::Role::Miss && depth.is_some() && gathered == depth
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass, a binding): the execution held back is recorded first, and
/// the list's run is no longer one the next execution can join without
/// binding again ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

#[inline]
fn hot_signature_slot(kind: u32, stride: u32) -> Option<usize> {
    match (kind, stride) {
        (0, 16) => Some(0),
        (1, 20) => Some(1),
        (2, 12) => Some(2),
        (10, 12) => Some(3),
        (0, 32) => Some(4),
        (1, 32) => Some(5),
        (2, 32) => Some(6),
        (10, 32) => Some(7),
        (0, 20) => Some(8),
        (1, 24) => Some(9),
        (2, 16) => Some(10),
        (10, 16) => Some(11),
        _ => None,
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and cached per thread as a `'static` reference (zero COM refcount
/// traffic per indirect execution and zero COM calls during thread teardown).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    type Entry = ((u32, u32), &'static ID3D12CommandSignature);
    static MADE: std::sync::Mutex<Vec<Entry>> = std::sync::Mutex::new(Vec::new());
    static HOT: [std::sync::atomic::AtomicPtr<ID3D12CommandSignature>; 12] =
        [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 12];
    thread_local! {
        static CACHE: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let hot_slot = crate::heap_marks::indirect_heap_fast()
        .then(|| hot_signature_slot(kind, stride))
        .flatten();
    if let Some(slot) = hot_slot {
        let ptr = HOT[slot].load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `ptr` was leaked once via `Box::leak` and published with Release.
            return Some(unsafe { &*ptr });
        }
    }
    let key = (kind, stride);
    if let Ok(Some(sig)) = CACHE.try_with(|cache| {
        cache
            .borrow()
            .iter()
            .find_map(|&(k, s)| (k == key).then_some(s))
    }) {
        if let Some(slot) = hot_slot {
            HOT[slot].store(sig as *const ID3D12CommandSignature as *mut _, Ordering::Release);
        }
        return Some(sig);
    }
    let sig = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, s)) = made.iter().find(|&&(k, _)| k == key) {
            s
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let sig: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
            made.push((key, sig));
            sig
        }
    };
    if let Some(slot) = hot_slot {
        HOT[slot].store(sig as *const ID3D12CommandSignature as *mut _, Ordering::Release);
    }
    let _ = CACHE.try_with(|cache| {
        let mut cache = cache.borrow_mut();
        if !cache.iter().any(|&(k, _)| k == key) {
            cache.push((key, sig));
        }
    });
    Some(sig)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }

    fn dedup(&mut self)
    where
        T: PartialEq,
    {
        if self.many.is_empty() {
            if self.len <= 1 {
                return;
            }
            let mut write = 1;
            for read in 1..self.len {
                if self.few[read] != self.few[write - 1] {
                    self.few[write] = self.few[read];
                    write += 1;
                }
            }
            self.len = write;
        } else {
            self.many.dedup();
            if self.many.len() <= N {
                let n = self.many.len();
                self.few[..n].copy_from_slice(&self.many);
                self.len = n;
                self.many.clear();
            }
        }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for Few<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A reader whose entries of a [`FreshTable`] were brought up to date at the
/// table's epoch, plus whether those entries read the tested depth target.
#[derive(Clone, Copy, Default)]
struct ReadyReader {
    plan: usize,
    tested_depth: usize,
    direct_len: u32,
    stores: bool,
    /// [`MARKED`] when it was readied: a reader whose stores do not all
    /// mark must declare its views unmarked itself.
    marked: bool,
    depth: bool,
}

impl ReadyReader {
    #[inline]
    fn same_reader(&self, other: &Self) -> bool {
        self.plan == other.plan
            && self.direct_len == other.direct_len
            && self.stores == other.stores
            && self.marked == other.marked
            && self.tested_depth == other.tested_depth
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// Whether this table holds at least one CBV (`group.has_cbv`), so
    /// [`State::copied`] and [`State::replay`] can invalidate stale constant
    /// snapshots across GPU `CopyBufferRegion` (`place_copy`) and RT-OFF list cuts.
    has_cbv: bool,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<ReadyReader>,
}

impl FreshTable {
    fn find_ready(&self, epoch: u64, reader: &ReadyReader) -> Option<bool> {
        (self.epoch == epoch)
            .then(|| self.ready.iter().find(|r| r.same_reader(reader)).map(|r| r.depth))
            .flatten()
    }

    fn note_ready(&mut self, epoch: u64, mut reader: ReadyReader, depth: bool) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.ready.clear();
        }
        if self.ready.len() < 16 {
            reader.depth = depth;
            self.ready.push(reader);
        }
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// Whether an entry of a table not made afresh, read again in a list for the
/// same reader with nothing changed in the list since, is left as it is
/// (`VICTORY_TABLE_SAME=1`; off when unset: every entry is gone through again
/// at every draw). Not entries read as unordered access.
/// Ported from Darner `426f5764a` (`101Leafy`).
fn table_same() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_TABLE_SAME");
        if on {
            tracing::info!("VICTORY_TABLE_SAME=1: unchanged non-UAV table entries at the same reader and epoch are skipped");
        }
        on
    })
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    #[inline]
    fn fold64(x: u64, y: u64) -> u64 {
        let p = u128::from(x) * u128::from(y);
        (p as u64) ^ ((p >> 64) as u64)
    }

    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let words = u64::from(a) << 32 | u64::from(b);
        let first = Self::fold64(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = Self::fold64(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }

    /// 4-way unrolled, ILP-friendly 64-bit hash of `n` 32-byte-strided
    /// descriptor records (12 bytes `[u64, u32]` each) at `table`
    /// (`VICTORY_DESC_SLOT_FAST=1`). Breaks the serial 2x128-bit multiply
    /// dependency chain across 4 independent lanes while reading the exact same
    /// 12-byte footprint per slot as [`Self::add`].
    ///
    /// # Safety
    /// `table + k * 32 .. table + k * 32 + 12` must be readable for all `k in 0..n`.
    unsafe fn hash_table_fast(table: u64, n: u32) -> u64 {
        const K0: u64 = 0x2d35_8dcc_aa6c_78a5;
        const K1: u64 = 0x8bb8_4b93_962e_acc9;
        const K2: u64 = 0x4b33_a62e_d433_d4a3;
        const K3: u64 = 0x4d5a_2da5_1de1_aa47;
        const M0: u64 = 0xa076_1d64_78bd_642f;
        const M1: u64 = 0xe703_7ed1_a0b4_28db;
        const M2: u64 = 0x8ebc_6af0_9c88_c6e3;
        const M3: u64 = 0x5899_65cc_7537_4cc3;

        let mut s0 = K0 ^ u64::from(n);
        let mut s1 = K1;
        let mut s2 = K2;
        let mut s3 = K3;

        let mut ptr = table as *const u8;
        let mut rem = n;
        while rem >= 4 {
            // SAFETY: caller guarantees `n` 32-byte-strided 12-byte records are readable.
            unsafe {
                let a0 = (ptr as *const u64).read_unaligned();
                let b0 = (ptr.add(8) as *const u32).read_unaligned();
                let a1 = (ptr.add(32) as *const u64).read_unaligned();
                let b1 = (ptr.add(40) as *const u32).read_unaligned();
                let a2 = (ptr.add(64) as *const u64).read_unaligned();
                let b2 = (ptr.add(72) as *const u32).read_unaligned();
                let a3 = (ptr.add(96) as *const u64).read_unaligned();
                let b3 = (ptr.add(104) as *const u32).read_unaligned();
                s0 = Self::fold64(s0 ^ a0, M0 ^ u64::from(b0)) ^ s0.rotate_left(23);
                s1 = Self::fold64(s1 ^ a1, M1 ^ u64::from(b1)) ^ s1.rotate_left(23);
                s2 = Self::fold64(s2 ^ a2, M2 ^ u64::from(b2)) ^ s2.rotate_left(23);
                s3 = Self::fold64(s3 ^ a3, M3 ^ u64::from(b3)) ^ s3.rotate_left(23);
                ptr = ptr.add(128);
            }
            rem -= 4;
        }
        while rem > 0 {
            // SAFETY: caller guarantees remaining records are readable.
            unsafe {
                let a = (ptr as *const u64).read_unaligned();
                let b = (ptr.add(8) as *const u32).read_unaligned();
                s0 = Self::fold64(s0 ^ a, M0 ^ u64::from(b)) ^ s0.rotate_left(23);
                ptr = ptr.add(32);
            }
            rem -= 1;
        }
        let lo = Self::fold64(s0 ^ K1, s1 ^ M2);
        let hi = Self::fold64(s2 ^ K3, s3 ^ M0);
        Self::fold64(lo ^ hi.rotate_left(29), K0 ^ u64::from(n))
    }
}

/// Write marks: whether a stage's views are declared marked ([`MARKED`]):
/// its pipeline's marks are complete, and the bound view heap has its table
/// of entries; without one the shaders find the sink's alone, and every
/// store through the heap marks nothing.
fn marks_declared(complete: bool, table: Option<&crate::write_marks::MarkViews>) -> bool {
    complete && table.is_some()
}

thread_local! {
    /// Whether `readable()` may use the zero-copy relaxed-cast SRV path on the
    /// alias source (`VICTORY_ALIAS_CAST=1`); set to `false` by `State::tables`
    /// when this draw/dispatch writes the source texture as a UAV or RTV.
    static ALLOW_ALIAS_CAST_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[inline]
fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
) {
    shadow.refresh(list, address, len);
    if kind == ResourceType::Uav {
        // A shader that cannot store to buffers leaves the range as
        // the title has it: nothing to find afterwards.
        if STORES.get() || !write_skip() {
            #[cfg(feature = "diagnostics")]
            crate::host::wide_write(address, len, 0);
            // Marked when the pipeline's marks cover its stores and the
            // copy has marks (`DeclRange::marked`).
            shadow.shader_writes_marked(list, address, len, MARKED.get() && shadow.mark_base().is_some());
        } else {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
            }
        }
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        readable_buffer(list, kind, &shadow, address, len);
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // `VICTORY_ALIAS_CAST=1`: if this placed R9G9B9E5 alias view's SRV
            // was created directly on its castable R32_UINT source (and this
            // draw does not write that source), transition `source` directly to
            // `SHADER_RESOURCE` and skip the `OwnAlias` texture copy completely.
            if crate::resource::alias_cast_on()
                && ALLOW_ALIAS_CAST_READ.get()
                && let Some(source) = crate::resource::alias_cast_active(*resource as This)
            {
                crate::texture::note_alias_cast_hit();
                let (tested, _) = TESTED_DEPTH.get();
                let state = if tested != 0 && tested == source.get() as usize {
                    TESTED_DEPTH.set((tested, true));
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    SHADER_RESOURCE
                };
                crate::list::ensure_state(list, source.get(), state);
                return;
            }
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            crate::texture::seed_pending(list, *resource as This);
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            // `VICTORY_DUMP_READS=1`: textures shaders read are dumped with the targets too
            // (a pass's input written in an earlier frame, which no pass of the frame writes).
            #[cfg(feature = "diagnostics")]
            {
                static READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                // Only textures the card writes (targets, depth, unordered access), not materials.
                if *READS.get_or_init(|| crate::switch::on("VICTORY_DUMP_READS"))
                    && crate::resource::host_copy(*resource as This).is_some_and(|t| t.flags() & 0x7 != 0)
                {
                    crate::capture::note_target(*resource as This);
                }
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// take together at most (`VICTORY_TEXSPK_PASS_MS=<n>`, 1 to 1000; unset or
/// 0: each run within `VICTORY_TEXTURE_STAGE_MS` alone, as before). The
/// slots left wait for the next frame's runs, as those past a run's time do
/// now; runs before a bake keep their own budget.
///
/// The pass runs several times a frame (its own, the early one at the
/// frame's first draw, 16 ms each in the launcher): walking through the
/// world it took 2.2-2.7 s of each 5 seconds in the stretches with frames
/// over 50 ms (3,000 uploads a second, every one through a staging buffer
/// made for it and detiled whole), 0.6-0.9 s in calm ones. With 8 ms (RTX
/// 4090, Ryzen 9 7950X3D, DLSS Quality, no frame cap, the walking route
/// through the first boat mission) the mean went from 39.4 to 47.0 fps.
/// What changes for the picture: a texture picked by index may show a frame
/// or more later in such a burst (its slot shows what it showed until then,
/// `VICTORY_SHOW_NEW_LATER`).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// A run's time within the frame's cap of `cap_ms` milliseconds when the
/// frame's runs took `spent_ns` nanoseconds already: no more than `span`.
fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

/// Effective per-frame texture pass cap in milliseconds from the configured
/// `VICTORY_TEXSPK_PASS_MS` baseline.
///
/// Cards with > 12 GiB VRAM and free room get twice the baseline cap (capped
/// at 1000 ms) so larger staging budgets can drain, and an active catch-up
/// burst (`on_time >= 1024`, `room`, not pressured) triples the baseline cap
/// instead of being clamped back down to the calm-frame cap. Cards at
/// `<= 12 GiB`, full cards (`!room`), or pressured host RAM keep the baseline
/// cap.
fn texspk_cap_ms(
    base_cap_ms: u64,
    vram_budget: Option<u64>,
    room: bool,
    pressured: bool,
    catchup_active: bool,
) -> u64 {
    const GIB: u64 = 1 << 30;
    if !room || pressured {
        return base_cap_ms;
    }
    let scaled = if catchup_active {
        base_cap_ms.saturating_mul(3)
    } else if vram_budget.is_some_and(|b| b > 12 * GIB) {
        base_cap_ms.saturating_mul(2)
    } else {
        base_cap_ms
    };
    scaled.min(1000)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use super::pass_span_left;
        use std::time::Duration;
        let ms = Duration::from_millis;
        // The first run of a frame: the run's own time, or the cap if less.
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        // Later runs: what the frame has left.
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        // Spent: nothing (the run stops at its first slot).
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    #[test]
    fn texspk_cap_scales_with_vram_and_catchup() {
        use super::texspk_cap_ms;
        const GIB: u64 = 1 << 30;
        // 12 GiB baseline keeps 8 ms when calm and scales to 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, false), 8);
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, true), 24);
        // >12 GiB (e.g. 16 GiB RTX 5080) with room doubles calm cap to 16 ms, 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, false), 16);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, true), 24);
        // Full card or host-RAM pressure never expands the cap.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), false, false, true), 8);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, true, true), 8);
        // Clamped at 1000 ms.
        assert_eq!(texspk_cap_ms(600, Some(16 * GIB), true, false, true), 1000);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// The bake's decoration records: the range at byte 0x78 of its
    /// constants, only a plausible one.
    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        use super::bake_record_range;
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty, reversed, implausibly long, or not there.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    /// Slot numbers among a bake's words: each once in the order they come,
    /// not 0, only those that hold a texture view, at most 1,024.
    #[test]
    fn bake_candidates_are_texture_slots_once() {
        use super::bake_candidates;
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[test]
    fn bake_pass_budget_skips_full_heap_when_sources_on() {
        assert_eq!(super::resolve_bake_ms(None, true), 0);
        assert_eq!(super::resolve_bake_ms(None, false), 1500);
        assert_eq!(super::resolve_bake_ms(Some(250), true), 250);
        assert_eq!(super::resolve_bake_ms(Some(0), false), 0);
    }

    #[test]
    fn desc_slot_fast_record_hash_correctness_and_bench() {
        // 1. Correctness across table sizes including small, odd, exact-4x, and large.
        for &n in &[0u32, 1, 2, 3, 4, 5, 7, 8, 15, 16, 64, 128] {
            let mut table = vec![[0u32; 8]; n.max(1) as usize];
            for (k, slot) in table.iter_mut().enumerate() {
                slot[0] = 0x5649_4557;
                slot[1] = (k as u32).wrapping_mul(0x9e37_79b9) ^ 0x1357;
                slot[2] = ((k as u32) + 1) | 0x4000_0000;
                slot[3] = 0xdead_beef;
                slot[7] = 0xcafe_babe;
            }
            let ptr = table.as_ptr() as u64;
            // SAFETY: `table` has at least `n` 32-byte slots.
            let h0 = unsafe { RecordHash::hash_table_fast(ptr, n) };
            let h1 = unsafe { RecordHash::hash_table_fast(ptr, n) };
            assert_eq!(h0, h1, "hash must be deterministic for n={n}");

            // Bytes [12..32) of each 32-byte slot MUST NOT affect the hash (exact 12-byte footprint).
            for slot in &mut table {
                slot[3] ^= 0xffff_ffff;
                slot[4] = 0x1111_2222;
                slot[5] = 0x3333_4444;
                slot[6] = 0x5555_6666;
                slot[7] ^= 0xaaaa_5555;
            }
            let h_pad = unsafe { RecordHash::hash_table_fast(ptr, n) };
            assert_eq!(h0, h_pad, "bytes [12..32) must not affect hash for n={n}");

            // Single-bit sensitivity across all 3 words of sampled slots.
            if n > 0 {
                for slot_i in [0usize, (n as usize) / 2, (n as usize) - 1] {
                    for word_i in 0..3 {
                        for bit in [0u32, 1, 15, 31] {
                            table[slot_i][word_i] ^= 1u32 << bit;
                            let h_mod = unsafe { RecordHash::hash_table_fast(ptr, n) };
                            table[slot_i][word_i] ^= 1u32 << bit;
                            assert_ne!(
                                h0, h_mod,
                                "bit flip failed to change hash at n={n} slot={slot_i} word={word_i} bit={bit}"
                            );
                        }
                    }
                }
            }

            // Position sensitivity: swapping two distinct slots changes hash.
            if n >= 2 {
                table.swap(0, 1);
                let h_swp = unsafe { RecordHash::hash_table_fast(ptr, n) };
                table.swap(0, 1);
                assert_ne!(h0, h_swp, "swapping slots 0 and 1 must change hash for n={n}");
            }
            if n >= 5 {
                table.swap(0, 4);
                let h_swp4 = unsafe { RecordHash::hash_table_fast(ptr, n) };
                table.swap(0, 4);
                assert_ne!(h0, h_swp4, "swapping slots 0 and 4 (same lane) must change hash for n={n}");
            }
        }

        // 2. Release microbenchmark: serial RecordHash::add vs 4-way unrolled hash_table_fast.
        let mut table = vec![[0u32; 8]; 256];
        for (k, slot) in table.iter_mut().enumerate() {
            slot[0] = 0x5649_4557;
            slot[1] = (k as u32).wrapping_mul(0x2d35_8dcc);
            slot[2] = (k as u32).wrapping_add(1) | 0x4000_0000;
        }
        let ptr = table.as_ptr() as u64;
        for &(n, iters) in &[(16u32, 200_000usize), (64, 80_000), (256, 30_000)] {
            let t0 = std::time::Instant::now();
            let mut acc_base = 0u64;
            for _ in 0..iters {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = ptr + u64::from(k) * 32;
                    // SAFETY: within `table`.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                acc_base ^= std::hint::black_box(h.0);
            }
            let base_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let mut acc_fast = 0u64;
            for _ in 0..iters {
                // SAFETY: within `table`.
                let h = unsafe { RecordHash::hash_table_fast(ptr, n) };
                acc_fast ^= std::hint::black_box(h);
            }
            let fast_ms = t1.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box((acc_base, acc_fast));
            println!(
                "BENCH[record_hash_n{n}]: serial={base_ms:.2}ms | fast_4way={fast_ms:.2}ms | speedup={:.2}x",
                base_ms / fast_ms.max(0.001)
            );
        }
    }
}

#[cfg(test)]
mod zero_alloc_tests {
    use super::{Few, FreshTable, ReadyReader, host_signature};

    #[test]
    fn fresh_table_fits_single_cache_line_bucket() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }
        const { assert!(std::mem::size_of::<FreshTable>() <= 48); }
        const { assert!(std::mem::size_of::<((u64, u32, u64), FreshTable)>() <= 64); }
    }

    #[test]
    fn ready_reader_layout_and_fresh_table_matching_and_clearing() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }

        let mut table = FreshTable { first: 10, has_cbv: true, epoch: 0, ready: Vec::new() };
        assert_eq!(table.ready.capacity(), 0);
        let r = |plan: usize, direct_len: u32, stores: bool, tested_depth: usize| ReadyReader {
            plan,
            tested_depth,
            direct_len,
            stores,
            marked: false,
            depth: false,
        };

        let r0 = r(0x1000, 4, false, 0);
        let r1 = r(0x1000, 4, true, 0);
        let r2 = r(0x1000, 5, false, 0);
        let r3 = r(0x1000, 4, false, 0xdead);

        assert_eq!(table.find_ready(1, &r0), None);
        table.note_ready(1, r0, false);
        assert_eq!(table.find_ready(1, &r0), Some(false));
        assert_eq!(table.find_ready(1, &ReadyReader { depth: true, ..r0 }), Some(false));
        assert_eq!(table.find_ready(1, &r1), None);
        assert_eq!(table.find_ready(1, &r2), None);
        assert_eq!(table.find_ready(1, &r3), None);

        table.note_ready(1, r1, false);
        table.note_ready(1, r2, true);
        table.note_ready(1, r3, true);
        assert_eq!(table.ready.len(), 4);
        assert_eq!(table.find_ready(1, &r2), Some(true));
        assert_eq!(table.find_ready(1, &r3), Some(true));

        // 5th through 16th are retained; 17th+ are capped at 16.
        for i in 4..20usize {
            table.note_ready(1, r(0x2000 + i, 1, false, 0), i % 2 == 0);
        }
        assert_eq!(table.ready.len(), 16);
        assert_eq!(table.find_ready(1, &r(0x2000 + 15, 1, false, 0)), Some(false));
        assert_eq!(table.find_ready(1, &r(0x2000 + 16, 1, false, 0)), None);

        // Advancing epoch clears previous readers while preserving Vec capacity.
        let cap = table.ready.capacity();
        assert_eq!(table.find_ready(2, &r0), None);
        table.note_ready(2, r3, true);
        assert_eq!(table.epoch, 2);
        assert_eq!(table.ready.len(), 1);
        assert_eq!(table.ready.capacity(), cap);
        assert_eq!(table.find_ready(2, &r3), Some(true));
        assert_eq!(table.find_ready(2, &r0), None);
        assert_eq!(table.find_ready(1, &r3), None);
    }

    #[test]
    fn few_dedup_and_eq_preserve_inline_invariant() {
        // Empty and single-element inline dedup.
        let mut a: Few<u32, 4> = Few::default();
        a.dedup();
        assert!(a.is_empty() && a.many.is_empty());
        a.push(9);
        a.dedup();
        assert_eq!(&*a, &[9]);
        assert!(a.many.is_empty());

        // Inline duplicates and exact-boundary inline dedup.
        let mut b: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 2] {
            b.push(x);
        }
        assert!(b.many.is_empty());
        b.dedup();
        assert_eq!(&*b, &[1, 2]);
        assert!(b.many.is_empty());
        assert_eq!(format!("{b:?}"), "[1, 2]");

        let mut exact: Few<u32, 4> = Few::default();
        for x in [1, 2, 3, 4] {
            exact.push(x);
        }
        assert!(exact.many.is_empty());
        exact.dedup();
        assert_eq!(&*exact, &[1, 2, 3, 4]);
        assert!(exact.many.is_empty());

        // Spilled staying spilled.
        let mut spilled: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4, 4, 5] {
            spilled.push(x);
        }
        assert!(!spilled.many.is_empty());
        spilled.dedup();
        assert_eq!(&*spilled, &[1, 2, 3, 4, 5]);
        assert!(!spilled.many.is_empty());

        // Spilled shrinking to exact inline boundary (`len == N`) moves back inline.
        let mut shrink_exact: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4] {
            shrink_exact.push(x);
        }
        assert!(!shrink_exact.many.is_empty());
        shrink_exact.dedup();
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4]);
        assert!(shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, exact);
        assert_ne!(shrink_exact, b);
        shrink_exact.push(5);
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4, 5]);
        assert!(!shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, spilled);

        // Spilled all-equal shrinks back inline and stays inline on next push.
        let mut all_eq: Few<u32, 4> = Few::default();
        for _ in 0..7 {
            all_eq.push(7);
        }
        assert!(!all_eq.many.is_empty());
        all_eq.dedup();
        assert_eq!(&*all_eq, &[7]);
        assert!(all_eq.many.is_empty());
        all_eq.push(8);
        assert_eq!(&*all_eq, &[7, 8]);
        assert!(all_eq.many.is_empty());
        assert_ne!(all_eq, b);
    }

    #[test]
    fn host_signature_shares_static_com_pointer_across_threads() {
        use windows::core::Interface;

        if crate::host::host().is_none() {
            return; // no host GPU
        }
        const THREADS: usize = 4;
        const DRAW: u32 = 0;
        const DISPATCH: u32 = 2;

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let draw_first = host_signature(DRAW, 16).expect("draw signature");
                    let disp_first = host_signature(DISPATCH, 12).expect("dispatch signature");
                    let draw_raw = draw_first.as_raw() as usize;
                    let disp_raw = disp_first.as_raw() as usize;
                    for _ in 0..32 {
                        let d = host_signature(DRAW, 16).expect("cached draw signature");
                        let c = host_signature(DISPATCH, 12).expect("cached dispatch signature");
                        assert_eq!(d.as_raw() as usize, draw_raw);
                        assert_eq!(c.as_raw() as usize, disp_raw);
                    }
                    (draw_raw, disp_raw)
                })
            })
            .collect();

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("worker thread should exit cleanly"))
            .collect();
        let expected = results[0];
        assert_ne!(expected.0, 0);
        assert_ne!(expected.1, 0);
        assert_ne!(expected.0, expected.1);
        for &r in &results[1..] {
            assert_eq!(r, expected);
        }

        // Verify zero COM refcount churn on repeated TLS cache hits.
        let sig = host_signature(DRAW, 16).expect("main thread draw signature");
        assert_eq!(sig.as_raw() as usize, expected.0);
        let refs_before = crate::host::references(sig);
        for _ in 0..64 {
            let hit = host_signature(DRAW, 16).expect("hot draw signature");
            assert_eq!(hit.as_raw() as usize, expected.0);
        }
        assert_eq!(crate::host::references(sig), refs_before);
    }

    /// Opt-in release microbenchmark comparing per-draw state paths:
    /// baseline (`Vec<u32>` + SipHash + `Arc::clone` + 40-byte tuple) vs
    /// optimized (`Few<u32, 16>` + `AddressHash` + borrowed `&Arc` + 24-byte `ReadyReader`).
    #[test]
    #[ignore]
    fn draw_zero_alloc_bench() {
        use std::collections::HashMap;
        use std::hash::BuildHasherDefault;
        use std::hint::black_box;
        use std::sync::Arc;
        use std::time::Instant;

        const DRAWS: usize = 250_000;
        let keys: [(usize, u64); 16] =
            std::array::from_fn(|i| (0x7fff_0000usize, 0x1_0000_0000u64 + (i as u64) * 0x1000));
        let shadows: [Arc<u64>; 16] = std::array::from_fn(|i| Arc::new(i as u64 + 1));

        let mut base_map: HashMap<(usize, u64), (u32, Option<Arc<u64>>)> = HashMap::new();
        let mut fast_map: HashMap<
            (usize, u64),
            (u32, Option<Arc<u64>>),
            BuildHasherDefault<crate::host::AddressHash>,
        > = HashMap::default();
        for (i, (&key, shadow)) in keys.iter().zip(&shadows).enumerate() {
            base_map.insert(key, (i as u32, Some(shadow.clone())));
            fast_map.insert(key, (i as u32, Some(shadow.clone())));
        }

        // Baseline loop
        let mut base_ready: Vec<((usize, usize, bool, usize), bool)> = Vec::new();
        let mut base_acc = 0u64;
        let t_base = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables
            let mut sel: Vec<u32> = vec![3, 1, 3];
            sel.sort_unstable();
            sel.dedup();
            base_acc = base_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready epoch refresh (40-byte tuple)
            let reader = (0x8000usize + (i & 3), 6usize, false, 0x5000usize);
            if i & 7 == 0 {
                base_ready.clear();
            }
            if let Some((_, depth)) = base_ready.iter().find(|(r, _)| *r == reader) {
                base_acc = base_acc.wrapping_add(u64::from(*depth));
            } else if base_ready.len() < 16 {
                base_ready.push((reader, false));
            }
            // root_srv_slots SipHash + Arc::clone hit
            let lookup = black_box(keys[i & 15]);
            if let Some((slot, shadow)) = base_map.get(&lookup) {
                let cloned = shadow.clone();
                base_acc = base_acc
                    .wrapping_add(u64::from(*slot))
                    .wrapping_add(cloned.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(base_acc);
        let base_ns = t_base.elapsed().as_nanos() as f64;

        // Optimized loop
        let mut fast_table = FreshTable { first: 0, has_cbv: true, epoch: 0, ready: Vec::new() };
        let mut fast_acc = 0u64;
        let t_fast = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables (zero heap alloc)
            let mut sel: Few<u32, 16> = Few::default();
            sel.push(3);
            sel.push(1);
            sel.push(3);
            if sel.len() > 1 {
                sel.sort_unstable();
                sel.dedup();
            }
            fast_acc = fast_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready packed 24-byte ReadyReader in Vec<ReadyReader>
            let epoch = (i >> 3) as u64 + 1;
            let reader = ReadyReader {
                plan: 0x8000usize + (i & 3),
                tested_depth: 0x5000usize,
                direct_len: 6,
                stores: false,
                marked: false,
                depth: false,
            };
            if let Some(depth) = fast_table.find_ready(epoch, &reader) {
                fast_acc = fast_acc.wrapping_add(u64::from(depth));
            } else {
                fast_table.note_ready(epoch, reader, false);
            }
            // root_srv_slots AddressHash + borrowed Arc hit (zero atomic)
            let lookup = black_box(keys[i & 15]);
            if let Some(&(slot, ref shadow)) = fast_map.get(&lookup) {
                fast_acc = fast_acc
                    .wrapping_add(u64::from(slot))
                    .wrapping_add(shadow.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(fast_acc);
        assert_eq!(base_acc, fast_acc);
        let fast_ns = t_fast.elapsed().as_nanos() as f64;

        println!(
            "Per-draw state ({DRAWS} draws): baseline(Vec+SipHash+Arc::clone+40B)={:.1} ns/draw | zero_alloc(Few+AddressHash+borrow+24B)={:.1} ns/draw | speedup={:.2}x",
            base_ns / DRAWS as f64,
            fast_ns / DRAWS as f64,
            base_ns / fast_ns
        );
    }
}

#[cfg(test)]
mod mark_tests {
    use super::*;
    use std::sync::Arc;

    /// A view heap without its table of entries (it could not be made):
    /// nothing through it is declared marked, whatever the pipeline.
    #[test]
    fn views_of_a_heap_without_its_table_are_not_marked() {
        assert!(!marks_declared(true, None));
        assert!(!marks_declared(false, None));
        if let Some(table) = crate::write_marks::MarkViews::new(4) {
            assert!(marks_declared(true, Some(&table)));
            assert!(!marks_declared(false, Some(&table)));
        }
    }

    /// A root UAV's view is found once for a list: on its first draw a slot
    /// is made from the copy found then, and a later draw at the same
    /// address, after a larger copy of that memory appeared, binds the same
    /// slot of the same copy. The words of its mark, the slot bound and the
    /// copy declared are always of one copy, from the 16 bytes below the
    /// address.
    #[test]
    fn root_views_are_found_once_for_a_list() {
        use victory_shader::emit::USER_VIEW_MARK;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let Some(heap) = crate::descriptor::test_view_heap(64) else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let memory = vec![0u64; 1 << 15];
        // 4 bytes past a multiple of 16.
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096) + 0x24;
        let mut state = State::default();
        state.heaps[0] = heap as usize;
        state.compute = vec![Root::View(addr)];
        let first = state.root_bound(&list, 0, true, false, false).expect("a first draw binds");
        let shadow: Arc<crate::shadow::Shadow> = first.shadow.clone().expect("a copy of the memory");
        let slot = first.slot.expect("bound from a slot of the list");
        // SAFETY: a live buffer.
        let buffer_gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() };
        assert_eq!(first.view_gpu, crate::write_marks::root_view_gpu(buffer_gpu, shadow.gpu(addr)));
        assert_eq!(first.view_gpu % 16, buffer_gpu % 16);
        assert_eq!(shadow.gpu(addr) - first.view_gpu, 4);
        // A larger copy of the same memory, then the next draw.
        let _larger = crate::shadow::find(addr - 0x24, 200 << 10);
        let again = state.root_bound(&list, 0, true, false, false).expect("a later draw binds");
        assert_eq!(again.slot, Some(slot), "the same slot");
        assert!(again.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &shadow)), "the same copy");
        assert_eq!(again.view_gpu, first.view_gpu);
        // Its words name that copy (with marks for this test).
        shadow.marks.store(91, std::sync::atomic::Ordering::Relaxed);
        state.root_bounds.push((0, again));
        let entry = crate::write_marks::mark_entry(Some(&*shadow), first.view_gpu, 1);
        assert_ne!(entry, victory_shader::emit::MARK_SINK_ENTRY);
        assert_eq!(state.host_word(true, USER_VIEW_MARK, 0, 0, None), entry[0]);
        assert_eq!(state.host_word(true, USER_VIEW_MARK + 1, 0, 0, None), entry[1]);
        // Another root parameter has no view found: the sink's.
        assert_eq!(state.host_word(true, USER_VIEW_MARK, 1, 0, None), victory_shader::emit::MARK_SINK);
        shadow.marks.store(0, std::sync::atomic::Ordering::Relaxed);
        state.root_bounds.clear();
        drop(state);
        drop(list);
        drop(memory);
    }
}

#[cfg(test)]
mod droot_tests {
    use super::*;
    use crate::root_args::Kind;

    fn populate_root_args(state: &mut State) {
        assert!(state.root_args.constants(0, &[1, 2, 3, 4]));
        assert!(state.root_args.view(1, Kind::Cbv, 0x1000));
        assert!(state.root_args.view(2, Kind::Srv, 0x2000));
        assert!(state.root_args.view(3, Kind::Uav, 0x3000));
        assert!(state.root_args.view(4, Kind::Table, 0x4000));
        // Confirm deduplication is active before the reset point.
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));
        assert!(!state.root_args.view(1, Kind::Cbv, 0x1000));
        assert!(!state.root_args.is_empty());
    }

    fn assert_all_re_emitted(state: &mut State) {
        assert!(state.root_args.is_empty(), "reset point did not clear root_args");
        assert!(state.root_args.constants(0, &[1, 2, 3, 4]));
        assert!(state.root_args.view(1, Kind::Cbv, 0x1000));
        assert!(state.root_args.view(2, Kind::Srv, 0x2000));
        assert!(state.root_args.view(3, Kind::Uav, 0x3000));
        assert!(state.root_args.view(4, Kind::Table, 0x4000));
    }

    #[test]
    fn root_args_reset_point_state_reset() {
        let mut state = State::default();
        state.host_list = (0x1234, 7);
        state.host_pipeline = 0x5678;
        state.host_roots = [0x11, 0x22];
        state.host_heaps = [0x33, 0x44];
        state.host_heaps_set = true;
        populate_root_args(&mut state);

        state.reset(std::ptr::null_mut());
        assert_eq!(state.host_list, (0, 0));
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert!(!state.host_heaps_set);
        assert_all_re_emitted(&mut state);
    }

    #[test]
    fn root_args_reset_point_heap_change() {
        let mut state = State::default();
        state.heaps = [0xA0, 0xB0];
        state.host_roots = [0x11, 0x22];
        populate_root_args(&mut state);

        state.clear_for_heap_change();
        assert_eq!(state.host_heaps, [0xA0, 0xB0]);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_roots, [0, 0]);
        assert_all_re_emitted(&mut state);
    }

    #[test]
    fn root_args_reset_point_root_signature_set() {
        let mut state = State::default();
        populate_root_args(&mut state);

        // Compute root signature change must NOT invalidate graphics root args.
        state.note_root_signature_set(true, 0xCAFE);
        assert_eq!(state.host_roots[1], 0xCAFE);
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));
        assert!(!state.root_args.view(1, Kind::Cbv, 0x1000));

        // Graphics root signature change MUST invalidate all graphics root args.
        state.note_root_signature_set(false, 0xBEEF);
        assert_eq!(state.host_roots[0], 0xBEEF);
        assert_all_re_emitted(&mut state);
    }

    #[test]
    fn root_args_reset_point_follow_host_list_switch_and_recording_epoch() {
        let mut state = State::default();
        state.follow_host_list_key((0x1000, 10));
        state.host_pipeline = 0xAA;
        state.host_roots = [0xBB, 0xCC];
        state.host_heaps = [0xDD, 0xEE];
        state.host_heaps_set = true;
        populate_root_args(&mut state);

        // Same host list and same recording epoch: tracking stays intact.
        state.follow_host_list_key((0x1000, 10));
        assert_eq!(state.host_pipeline, 0xAA);
        assert_eq!(state.host_roots, [0xBB, 0xCC]);
        assert!(state.host_heaps_set);
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));

        // Different host list: everything cleared (draws and dispatches alike).
        state.follow_host_list_key((0x2000, 10));
        assert_eq!(state.host_list, (0x2000, 10));
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_heaps, [0, 0]);
        assert!(!state.host_heaps_set);
        assert_all_re_emitted(&mut state);

        // Same host list after HostList::reset bumped recording_epoch: everything cleared.
        state.host_pipeline = 0x11;
        state.host_roots = [0x22, 0x33];
        state.host_heaps_set = true;
        state.follow_host_list_key((0x2000, 11));
        assert_eq!(state.host_list, (0x2000, 11));
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert!(!state.host_heaps_set);
        assert_all_re_emitted(&mut state);
    }

    #[test]
    fn root_args_reset_points_replay_execute_indirect_and_host_list_epochs() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let Ok(list) = host.new_list() else {
            return;
        };

        let mut state = State::default();
        state.follow_host_list(&list);
        state.host_pipeline = 0x100;
        state.host_roots = [0x200, 0x300];
        state.host_heaps_set = true;
        populate_root_args(&mut state);

        // Mid-recording changed_something() bumps list.epoch() (invalidating TABLE_SAME),
        // but must NOT bump list.recording_epoch() or flush host bindings / root_args.
        let epoch_before = list.epoch();
        let rec_before = list.recording_epoch();
        list.changed_something();
        assert_ne!(list.epoch(), epoch_before);
        assert_eq!(list.recording_epoch(), rec_before);
        state.follow_host_list(&list);
        assert_eq!(state.host_pipeline, 0x100);
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));

        // State::replay MUST clear root_args and host tracking.
        state.replay(&list);
        assert_eq!(state.host_list, (0, 0));
        assert_eq!(state.host_roots, [0, 0]);
        assert_all_re_emitted(&mut state);

        // State::execute_indirect MUST clear root_args even on early return.
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));
        assert!(!state.execute_indirect(&list, (0, 16, 1), (0, 0), None));
        assert_all_re_emitted(&mut state);

        // HostList::reset MUST bump recording_epoch and cause follow_host_list to clear.
        state.follow_host_list(&list);
        state.host_pipeline = 0x555;
        state.host_roots = [0x666, 0x777];
        state.host_heaps_set = true;
        populate_root_args(&mut state);
        list.close();
        list.reset();
        assert_ne!(list.recording_epoch(), rec_before);
        state.follow_host_list(&list);
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert!(!state.host_heaps_set);
        assert_all_re_emitted(&mut state);
    }

    #[test]
    fn table_same_entry_cache_invalidation_and_depth_flag() {
        let k_srv: SameEntry = (0x1000, 0x2000, ResourceType::Srv, [1, 2, 3, 4], 0x5000, 0);
        let k_cbv: SameEntry = (0x1000, 0x2000, ResourceType::Cbv, [1, 2, 3, 4], 0x5000, 0);
        let k_diff_rec: SameEntry = (0x1000, 0x2000, ResourceType::Srv, [1, 2, 3, 9], 0x5000, 0);
        let k_diff_depth: SameEntry = (0x1000, 0x2000, ResourceType::Srv, [1, 2, 3, 4], 0x6000, 0);
        let k_diff_cast: SameEntry = (0x1000, 0x2000, ResourceType::Srv, [1, 2, 3, 4], 0x5000, 1);

        // Epoch 100: miss, then store with depth=true, then hit returns Some(true).
        assert_eq!(same_entry_lookup(100, &k_srv), None);
        same_entry_store(100, k_srv, true);
        assert_eq!(same_entry_lookup(100, &k_srv), Some(true));

        // Different kind, record words, tested depth target, or alias_cast_gen all miss.
        assert_eq!(same_entry_lookup(100, &k_cbv), None);
        assert_eq!(same_entry_lookup(100, &k_diff_rec), None);
        assert_eq!(same_entry_lookup(100, &k_diff_depth), None);
        assert_eq!(same_entry_lookup(100, &k_diff_cast), None);

        // Store non-depth entry; both stay distinct in the same epoch.
        same_entry_store(100, k_cbv, false);
        assert_eq!(same_entry_lookup(100, &k_srv), Some(true));
        assert_eq!(same_entry_lookup(100, &k_cbv), Some(false));

        // Epoch advances to 101: all prior entries are invalidated.
        assert_eq!(same_entry_lookup(101, &k_srv), None);
        assert_eq!(same_entry_lookup(101, &k_cbv), None);

        // Cap at 256 entries per epoch.
        for i in 0..300u64 {
            let k: SameEntry = (0x8000 + i * 32, 0x2000, ResourceType::Srv, [i, 0, 0, 0], 0, 0);
            same_entry_store(102, k, i % 2 == 0);
        }
        assert_eq!(same_entry_lookup(102, &(0x8000, 0x2000, ResourceType::Srv, [0, 0, 0, 0], 0, 0)), Some(true));
        assert_eq!(same_entry_lookup(102, &(0x8000 + 255 * 32, 0x2000, ResourceType::Srv, [255, 0, 0, 0], 0, 0)), Some(false));
        assert_eq!(same_entry_lookup(102, &(0x8000 + 256 * 32, 0x2000, ResourceType::Srv, [256, 0, 0, 0], 0, 0)), None);
    }

    #[test]
    fn batch_break_env_modes() {
        assert!(!parse_batch_break(None));
        assert!(!parse_batch_break(Some("")));
        assert!(!parse_batch_break(Some("0")));
        assert!(!parse_batch_break(Some(" 0 ")));
        assert!(parse_batch_break(Some("1")));
        assert!(parse_batch_break(Some(" 1 ")));
    }

    /// Ported Darner 4938c39 (`VICTORY_INDIRECT_BATCH_BREAK`): under mode 2,
    /// an indirect dispatch whose argument range a shader since the batch
    /// opened was declared to write ends the open batch even without a title
    /// barrier, while disjoint dispatches stay batched. Re-declaring the same
    /// range after a new batch opens still breaks the new batch despite
    /// `gpu_written` deduplication, and `break_on_write = false` keeps the
    /// legacy behaviour.
    #[test]
    fn batch_break_on_declared_argument_write() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const DISPATCH: u32 = 2;
        const LEN: usize = 64 << 10;
        const WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // SAFETY: memory of our own, never freed (shadow registry keeps its copy).
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        crate::shadow::register(0x5a5a_4938, base, LEN as u64);
        let Some(args) = crate::shadow::find_any(base, 256) else {
            list.close();
            return;
        };

        let a = base;
        let b = base + 32;
        let c = base + 64;

        // 1. With break_on_write = true (default):
        let mut state = State::default();
        // Dispatch #1 opens batch #1 (`clamped = true`) and starts a fresh WriteLog.
        let (_, _, _, opened1) = state.batched_with(&list, &args, (a, 12), DISPATCH, 2, true).expect("batch 1");
        assert!(opened1, "first dispatch opens batch 1");
        assert!(!list.batch_written(a, 12));
        assert!(!list.batch_written(c, 12));

        // Preceding compute shader declares a UAV write covering `c` (e.g. CS_BatchCullMeshlets).
        args.shader_writes(&list, c, 32);
        assert!(!list.batch_written(b, 12), "disjoint record b is not written");
        assert!(list.batch_written(c, 12), "record c overlaps declared write");

        // Dispatch #2 reads disjoint `b`: stays in batch #1 (`opened = false`).
        let (_, _, _, opened2) = state.batched_with(&list, &args, (b, 12), DISPATCH, 2, true).expect("batch 1 reuse");
        assert!(!opened2, "disjoint dispatch stays in open batch");

        // Dispatch #3 reads `c` with NO title barrier: MUST break batch #1 and open batch #2!
        let (_, _, _, opened3) = state.batched_with(&list, &args, (c, 12), DISPATCH, 2, true).expect("batch 2");
        assert!(opened3, "dispatch reading shader-written arguments must open a new batch");
        assert!(!list.batch_written(c, 12), "new batch clears prior writes");

        // Dispatch #4 reads `c` again with no new writes: stays in batch #2.
        let (_, _, _, opened4) = state.batched_with(&list, &args, (c, 12), DISPATCH, 2, true).expect("batch 2 reuse");
        assert!(!opened4, "unwritten record stays in batch 2");

        // Re-declaring the exact SAME `(args, c, 32)` write (already in `gpu_written` dedup set!)
        // must STILL mark `batch_writes` so Dispatch #5 breaks batch #2!
        args.shader_writes(&list, c, 32);
        assert!(list.batch_written(c, 12), "repeated shader write after new batch must be noted");
        let (_, _, _, opened5) = state.batched_with(&list, &args, (c, 12), DISPATCH, 2, true).expect("batch 3");
        assert!(opened5, "repeated declared write must break batch 2");

        // `note_batch_write` (in-place / write-combined path) also breaks the batch.
        list.note_batch_write(b, 16);
        assert!(list.batch_written(b, 12));
        let (_, _, _, opened6) = state.batched_with(&list, &args, (b, 12), DISPATCH, 2, true).expect("batch 4");
        assert!(opened6, "note_batch_write must break open batch");

        list.close();
        list.reset();
        // After reset, batch_writes is cleared to None (`batch_written` defaults to conservative true).
        assert!(list.batch_written(a, 12));

        // 2. With break_on_write = false (`VICTORY_INDIRECT_BATCH_BREAK=0`):
        let mut legacy = State::default();
        let (_, _, _, leg1) = legacy.batched_with(&list, &args, (a, 12), DISPATCH, 2, false).expect("legacy 1");
        assert!(leg1);
        args.shader_writes(&list, c, 32);
        let (_, _, _, leg2) = legacy.batched_with(&list, &args, (c, 12), DISPATCH, 2, false).expect("legacy 2");
        assert!(!leg2, "with break disabled, mode 2 keeps the open batch");

        list.close();
        list.reset();
    }

    /// Regression for cpu-review HIGH finding on 48d7c6aa3: an unaliased
    /// uploaded texture must NOT be retired at `looks == 0` (+4 frames),
    /// because late (>4-frame) non-aliased CPU/DirectStorage fills rely on the
    /// full `RECHECK_FRAMES` ladder `[4, 12, 40, 120, 400]`.
    #[test]
    fn tex_skip_keeps_all_late_rechecks_for_unaliased_textures() {
        use crate::descriptor::host::Told;
        let at = 0x7fea_0000_0000u64;
        let len = 65_536u64;
        let print = 0x1234_5678_9abc_def0u64;
        assert!(
            crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize).is_empty(),
            "test address must be unaliased"
        );
        let mut frame = 100u64 + RECHECK_FRAMES[0];
        for looks in 0u8..4 {
            let next = next_recheck_told(frame, at, len, print, looks, 100);
            match next {
                Told::Recheck(due, span, got_print, got_looks, uploaded) => {
                    assert_eq!(due, frame + RECHECK_FRAMES[usize::from(looks) + 1]);
                    assert_eq!(span, (at, len));
                    assert_eq!(got_print, print);
                    assert_eq!(got_looks, looks + 1);
                    assert_eq!(uploaded, 100);
                    frame = due;
                }
                other => panic!("unaliased recheck must stay active at looks={looks}, got {other:?}"),
            }
        }
        assert!(matches!(next_recheck_told(frame, at, len, print, 4, 100), Told::Done(None)));
    }

    #[test]
    fn reflect_v2_draw_miss_seed_gather_dedup_and_reset() {
        use crate::ambient::Role;
        let depth_a = Some((0x1000usize, [1920, 1080]));
        let depth_b = Some((0x2000usize, [1920, 1080]));
        let depth_a_resized = Some((0x1000usize, [1280, 720]));

        // Never skips when dedup mode is off (`dedup = false`).
        assert!(!ambient_skip_gather(depth_a, Role::Miss, false, depth_a));
        assert!(!ambient_skip_gather(depth_a, Role::Resolve, true, depth_a));
        assert!(!ambient_skip_gather(depth_a, Role::Radiance, true, depth_a));
        assert!(!ambient_skip_gather(depth_a, Role::Alpha, true, depth_a));

        // First miss on list (`gathered = None`) gathers; second with same
        // `(depth_resource, depth_size)` skips redundant `place + gather`.
        assert!(!ambient_skip_gather(None, Role::Miss, true, depth_a));
        assert!(ambient_skip_gather(depth_a, Role::Miss, true, depth_a));

        // Different depth resource, different size, or unknown depth re-gathers.
        assert!(!ambient_skip_gather(depth_a, Role::Miss, true, depth_b));
        assert!(!ambient_skip_gather(depth_a, Role::Miss, true, depth_a_resized));
        assert!(!ambient_skip_gather(depth_a, Role::Miss, true, None));

        // `State::reset` clears `ambient_gathered`.
        let mut state = State::default();
        state.ambient_gathered = depth_a;
        state.reset(std::ptr::null_mut());
        assert_eq!(state.ambient_gathered, None);
    }

    #[test]
    fn texflicker_res_texpar_batch_safe_policy() {
        use std::ffi::OsStr;
        assert!(!texpar_batch_safe_from(None));
        assert!(!texpar_batch_safe_from(Some(OsStr::new(""))));
        assert!(!texpar_batch_safe_from(Some(OsStr::new("0"))));
        assert!(texpar_batch_safe_from(Some(OsStr::new("1"))));
        if std::env::var_os("VICTORY_TEXPAR_BATCH_SAFE").is_none() {
            assert!(!texpar_batch_safe());
        }
        // Legacy (`batch_safe = false`): Phase 2a ignores `at_time`, Phase 3 aborts mid-batch.
        assert!(!texpar_batch_stop_collect(false, true, false));
        assert!(texpar_batch_stop_collect(false, false, true));
        assert!(texpar_batch_abort_staged_upload(false, true, false));
        assert!(texpar_batch_abort_staged_upload(false, false, true));
        assert!(!texpar_batch_abort_staged_upload(false, false, false));

        // Safe (`batch_safe = true`): Phase 2a stops on `at_time` before allocating
        // more `HostTexture`s; Phase 3 never abandons already-staged uploads.
        assert!(texpar_batch_stop_collect(true, true, false));
        assert!(texpar_batch_stop_collect(true, false, true));
        assert!(!texpar_batch_stop_collect(true, false, false));
        assert!(!texpar_batch_abort_staged_upload(true, true, false));
        assert!(!texpar_batch_abort_staged_upload(true, false, true));
        assert!(!texpar_batch_abort_staged_upload(true, true, true));
    }

    #[test]
    fn rt_off_v2_state_sync_and_ambient_depth_invalidation() {
        // Default unset RT-OFF preserves exact legacy predicate.
        assert!(!should_follow_host_list(false, false, false));
        assert!(!ambient_invalidates_depth_cache(false, false));

        // RT-OFF with VICTORY_STATE_SYNC_FIX=1 gets the same follow_host_list
        // protection as RT-ON and invalidates cached depth state after Role::Resolve.
        assert!(should_follow_host_list(false, false, true));
        assert!(should_follow_host_list(false, true, false));
        assert!(should_follow_host_list(true, false, false));
        assert!(ambient_invalidates_depth_cache(true, false));
        assert!(ambient_invalidates_depth_cache(false, true));

        // Epoch change resets cached host PSO, root signatures, and heap flags.
        let mut state = State::default();
        state.host_list = (0x1000, 1);
        state.host_pipeline = 0xAA;
        state.host_roots = [0xBB, 0xCC];
        state.host_heaps = [0xDD, 0xEE];
        state.host_heaps_set = true;
        state.follow_host_list_key((0x1000, 2));
        assert_eq!(state.host_list, (0x1000, 2));
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_heaps, [0, 0]);
        assert!(!state.host_heaps_set);
    }

    /// RT/DSV-scoped `HostList::state_epoch` fix: first-seen SRV binds
    /// (`Entry::Vacant`) and SRV<->UAV transitions do NOT bump `state_epoch`
    /// (eliminating the per-draw false-invalidation storm), whereas leaving
    /// `RENDER_TARGET`, `DEPTH_WRITE`, or `DEPTH_READ` (`0x34`) and
    /// `HostList::reset` DO bump `state_epoch`.
    #[test]
    fn rt_on_selective_rt_dsv_state_epoch_invalidation() {
        const RENDER_TARGET: u32 = 0x4;
        const UNORDERED_ACCESS: u32 = 0x8;
        let Some(host) = crate::host::host() else { return };
        let list = host.new_list().expect("host list");
        let rt_tex = crate::resource::test_committed_texture(28, 1 | 4); // RGBA8, RT|UAV
        let ds_tex = crate::resource::test_committed_texture(40, 2);     // D32_FLOAT, DSV
        let srv_tex = crate::resource::test_committed_texture(28, 4);    // RGBA8, UAV (non-RT)

        let e0 = list.state_epoch();
        assert_ne!(e0, 0);

        // 1. Entry::Vacant first-seen SRV bind must NOT bump state_epoch (even though list.epoch bumps).
        let ep0 = list.epoch();
        let _ = list.transition(srv_tex, SHADER_RESOURCE);
        assert_ne!(list.epoch(), ep0, "list.epoch must bump on first transition");
        assert_eq!(list.state_epoch(), e0, "Entry::Vacant SRV bind must NOT bump state_epoch");

        // 2. Non-RT/DSV transitions (SRV <-> UAV) must NOT bump state_epoch.
        let _ = list.transition(srv_tex, UNORDERED_ACCESS);
        assert_eq!(list.state_epoch(), e0, "SRV -> UAV must NOT bump state_epoch");
        let _ = list.transition(srv_tex, SHADER_RESOURCE);
        assert_eq!(list.state_epoch(), e0, "UAV -> SRV must NOT bump state_epoch");

        // 3. Entering RENDER_TARGET (Entry::Vacant) does not bump, but LEAVING RENDER_TARGET DOES bump!
        let _ = list.transition(rt_tex, RENDER_TARGET);
        assert_eq!(list.state_epoch(), e0);
        let _ = list.transition(rt_tex, SHADER_RESOURCE);
        let e1 = list.state_epoch();
        assert_ne!(e1, e0, "RENDER_TARGET -> SHADER_RESOURCE MUST bump state_epoch");

        // 4. Leaving DEPTH_WRITE or DEPTH_READ MUST bump state_epoch!
        let _ = list.transition(ds_tex, DEPTH_WRITE);
        assert_eq!(list.state_epoch(), e1);
        let _ = list.transition(ds_tex, DEPTH_READ);
        let e2 = list.state_epoch();
        assert_ne!(e2, e1, "DEPTH_WRITE -> DEPTH_READ MUST bump state_epoch");
        let _ = list.transition(ds_tex, DEPTH_WRITE);
        let e3 = list.state_epoch();
        assert_ne!(e3, e2, "DEPTH_READ -> DEPTH_WRITE MUST bump state_epoch");

        // 5. HostList::reset MUST bump state_epoch.
        list.close();
        list.reset();
        assert_ne!(list.state_epoch(), e3, "HostList::reset MUST bump state_epoch");
        list.close();
        list.reset();

        crate::resource::test_release_resource(srv_tex);
        crate::resource::test_release_resource(ds_tex);
        crate::resource::test_release_resource(rt_tex);
    }

    #[test]
    fn robbery_bloom_reflect_effect_preserves_state_and_clears_slots() {
        use crate::reflect_fast::ClearEffect;
        let mut state = State::default();
        state.host_heaps = [0x1111, 0x2222];
        state.host_heaps_set = true;
        state.host_roots = [0x3333, 0x4444];
        state.host_pipeline = 0x5555;
        state.clear_uav_slots.push((0x9000, 1, 0x1000, 26, 0, 7));
        populate_root_args(&mut state);

        // Zero-WFI in-heap hardware ClearUnorderedAccessViewFloat preserves
        // ALL host heap, root signature, pipeline, and graphics root_args state.
        state.apply_reflect_effect(ClearEffect::Preserved);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert_eq!(state.host_roots, [0x3333, 0x4444]);
        assert_eq!(state.host_pipeline, 0x5555);
        assert!(!state.root_args.is_empty());

        // In-heap compute pass clears only compute root & pipeline, keeping
        // heaps and graphics root_args intact.
        state.apply_reflect_effect(ClearEffect::ComputeState);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert_eq!(state.host_roots, [0x3333, 0]);
        assert_eq!(state.host_pipeline, 0);
        assert!(!state.root_args.is_empty());

        // Fallback heap switch invalidates heaps, roots, pipeline, and root_args.
        state.host_roots[1] = 0x4444;
        state.host_pipeline = 0x5555;
        state.apply_reflect_effect(ClearEffect::HeapChanged);
        assert!(!state.host_heaps_set);
        assert_eq!(state.host_heaps, [0, 0]);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_pipeline, 0);
        assert_all_re_emitted(&mut state);

        // tables_done() and reset() clear per-list cached clear UAV slots.
        assert_eq!(state.clear_uav_slots.len(), 1);
        state.tables_done(false);
        assert!(state.clear_uav_slots.is_empty());
        state.clear_uav_slots.push((0xA000, 1, 0x2000, 26, 1, 9));
        state.reset(std::ptr::null_mut());
        assert!(state.clear_uav_slots.is_empty());
    }

    /// `ClearEffect::Preserved` keeps cached heaps, root signatures, pipeline,
    /// and graphics root arguments 100% intact (zero rebind / zero WFI cost).
    #[test]
    fn rt_on_clear_effect_preserves_state_cache() {
        use crate::reflect_fast::ClearEffect;
        let mut state = State::default();
        state.host_heaps = [0x1111, 0x2222];
        state.host_heaps_set = true;
        state.host_roots = [0x3333, 0x4444];
        state.host_pipeline = 0x5555;
        assert!(state.root_args.constants(0, &[1, 2, 3, 4]));

        // Preserved (in-heap ClearUnorderedAccessViewFloat): NOTHING invalidated.
        state.apply_reflect_effect(ClearEffect::Preserved);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_roots, [0x3333, 0x4444]);
        assert_eq!(state.host_pipeline, 0x5555);
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));

        // ComputeState (in-heap room_clear / env_clear / room_clamp): heaps & graphics state preserved.
        state.apply_reflect_effect(ClearEffect::ComputeState);
        assert_eq!(state.host_heaps, [0x1111, 0x2222]);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_roots, [0x3333, 0]);
        assert_eq!(state.host_pipeline, 0);
        assert!(!state.root_args.constants(0, &[1, 2, 3, 4]));

        // HeapChanged (fallback): invalidates heaps, roots, pipeline, and root_args.
        state.host_roots = [0x3333, 0x4444];
        state.host_pipeline = 0x5555;
        state.apply_reflect_effect(ClearEffect::HeapChanged);
        assert_eq!(state.host_heaps, [0, 0]);
        assert!(!state.host_heaps_set);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_pipeline, 0);
        assert!(state.root_args.constants(0, &[1, 2, 3, 4]));
    }

    #[test]
    fn ihf_fast_execute_indirect_preserves_root_args_while_unset_clears() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let mut state = State::default();
        state.follow_host_list(&list);
        assert!(state.root_args.constants(0, &[10, 20, 30, 40]));
        assert!(state.root_args.view(1, crate::root_args::Kind::Table, 0xabcd_0000));
        assert!(!state.root_args.constants(0, &[10, 20, 30, 40]));

        // Fast mode preserves graphics root_args across indirect execution.
        assert!(!state.execute_indirect_mode(&list, (0, 16, 1), (0, 0), None, true));
        assert!(!state.root_args.constants(0, &[10, 20, 30, 40]));
        assert!(!state.root_args.view(1, crate::root_args::Kind::Table, 0xabcd_0000));

        // Unset mode clears root_args before and after (100% baseline behavior).
        assert!(!state.execute_indirect_mode(&list, (0, 16, 1), (0, 0), None, false));
        assert!(state.root_args.constants(0, &[10, 20, 30, 40]));
        assert!(state.root_args.view(1, crate::root_args::Kind::Table, 0xabcd_0000));

        // Hot signature slot mapping covers all 12 standard D3D12 indirect pairs.
        assert_eq!(hot_signature_slot(0, 16), Some(0));
        assert_eq!(hot_signature_slot(1, 20), Some(1));
        assert_eq!(hot_signature_slot(2, 12), Some(2));
        assert_eq!(hot_signature_slot(10, 12), Some(3));
        assert_eq!(hot_signature_slot(0, 32), Some(4));
        assert_eq!(hot_signature_slot(10, 32), Some(7));
        assert_eq!(hot_signature_slot(99, 16), None);

        list.close();
        list.reset();
    }

    /// Regression for the HW RT-ON crash under `VICTORY_PM4_FAST=1`
    /// (`nvwgf2umx.dll+0x6f8ee5` after `a shader reads a root view the title
    /// did not set slot=230`): `State::bind_fast` must handle every slot in
    /// `SLOT_TLAS_BASE..=SLOT_TLAS_MAX` in exact parity with `State::bind`
    /// (both dropping dispatches when `tlas_gpu_va` returns 0 and binding the
    /// resolved TLAS GPU VA when non-zero, for both compute and graphics).
    #[test]
    fn pm4_fast_bind_fast_handles_tlas_slots_in_parity_with_bind() {
        use victory_shader::emit::{SLOT_TLAS_BASE, SLOT_TLAS_MAX};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let heap_this = crate::descriptor::test_view_heap(64).expect("test view heap");
        let list = host.new_list().expect("host command list");
        // Live buffer for a valid aligned GPU VA when testing the non-zero TLAS path.
        let backing = vec![0u64; 1024];
        let shadow = crate::shadow::find(backing.as_ptr() as u64, 256).expect("shadow buffer");
        let live_tlas_gpu = shadow.gpu(backing.as_ptr() as u64) & !255;
        assert_ne!(live_tlas_gpu, 0);

        let heap = crate::descriptor::heap(heap_this);
        let table_base = heap.handle(0).expect("slot 0 handle");
        let tlas_specs: [(u8, u8, u32, u64); 3] = [
            (SLOT_TLAS_BASE, 0, 8, 0x0000_1234_5678_0000),
            (SLOT_TLAS_BASE + 5, 0, 16, 0x0000_2345_6789_0000),
            (SLOT_TLAS_MAX, 2, 24, 0x0000_3456_789a_0000),
        ];
        // Record real RT acceleration structure SRVs (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE = 11`).
        const RT_AS_DIM: u32 = 11;
        for &(_, _, dword, console_va) in &tlas_specs {
            let mut desc = [0u32; 10];
            desc[1] = RT_AS_DIM;
            desc[4] = console_va as u32;
            desc[5] = (console_va >> 32) as u32;
            crate::descriptor::create_srv(
                std::ptr::null(),
                std::ptr::null(),
                &desc,
                table_base + u64::from(dword) * 4,
            );
        }
        let tlas_triples: Vec<(u8, u8, u32)> = tlas_specs.iter().map(|&(s, t, d, _)| (s, t, d)).collect();
        let expected_vas: Vec<u64> = tlas_specs.iter().map(|&(_, _, _, va)| va).collect();

        for compute in [true, false] {
            let pipeline = HostPipeline::test_tlas_pipeline(compute, &tlas_triples)
                .expect("synthetic TLAS HostPipeline");
            for fast_mode in [false, true] {
                let _pm4 = crate::pm4_fast::TestGuard::set(fast_mode);
                crate::root_args::with_state_dedup(true, || {
                    let mut state = State::default();
                    state.set_heaps(&[heap_this]);
                    state.set_table(compute, 0, table_base);
                    state.set_table(compute, 2, table_base);

                    // 1. `tlas_gpu_va == 0` -> MUST drop (return false) in both slow and fast paths.
                    if !compute && fast_mode {
                        state.fast_mut().last_gfx_pso = 0xdead_beef;
                    }
                    let (ok_zero, seen_zero) = crate::hwrt::with_test_tlas_va(0, || {
                        state.bind(&list, &pipeline, compute)
                    });
                    assert!(
                        !ok_zero,
                        "compute={compute} pm4_fast={fast_mode}: gpu==0 TLAS must drop dispatch/draw"
                    );
                    assert_eq!(
                        seen_zero,
                        vec![expected_vas[0]],
                        "compute={compute} pm4_fast={fast_mode}: must resolve console_va from table before dropping"
                    );
                    if !compute && fast_mode {
                        assert_eq!(
                            state.fast.as_deref().unwrap().last_gfx_pso,
                            0,
                            "bind_fast drop must reset last_gfx_pso"
                        );
                    }

                    // 2. Non-zero TLAS GPU VA -> MUST resolve all 3 TLAS slots and bind them as Kind::Srv.
                    let (ok_live, seen_live) = crate::hwrt::with_test_tlas_va(live_tlas_gpu, || {
                        state.bind(&list, &pipeline, compute)
                    });
                    assert!(
                        ok_live,
                        "compute={compute} pm4_fast={fast_mode}: live TLAS must bind"
                    );
                    assert_eq!(
                        seen_live, expected_vas,
                        "compute={compute} pm4_fast={fast_mode}: all TLAS slots must resolve exact console VAs"
                    );
                    // Verify root_arg recorded all 3 SRV bindings (re-asking returns false = already bound).
                    for param in 0..tlas_triples.len() as u32 {
                        let already_bound = if compute {
                            !state.compute_root_args.view_tracked(
                                param,
                                crate::root_args::Kind::Srv,
                                live_tlas_gpu,
                                true,
                            )
                        } else if fast_mode {
                            !state.fast_mut().root_args.view(
                                param,
                                crate::root_args::Kind::Srv,
                                live_tlas_gpu,
                            )
                        } else {
                            !state.root_args.view(
                                param,
                                crate::root_args::Kind::Srv,
                                live_tlas_gpu,
                            )
                        };
                        assert!(
                            already_bound,
                            "compute={compute} pm4_fast={fast_mode} param={param}: TLAS root SRV must be bound"
                        );
                    }
                    if !compute && fast_mode {
                        assert_eq!(
                            state.fast.as_deref().unwrap().last_gfx_pso,
                            pipeline.pso.as_raw() as usize,
                            "bind_fast under state_dedup_on (gfx_skip_on) must record last_gfx_pso"
                        );
                    }
                });
            }
        }
        list.close();
        list.reset();
        drop(backing);
    }

    /// Verifies `pm4_fast` root-bank lookup parity (`root_table`, `root_view_addr`,
    /// `root_constants`) and `clear_batch` / `fresh_mru` invalidation hygiene.
    #[test]
    fn pm4_fast_bind_parity_root_table_clear_batch_and_fresh_mru() {
        for compute in [false, true] {
            let mut slow = State::default();
            let mut fast = State::default();
            {
                let _g = crate::pm4_fast::TestGuard::set(false);
                slow.set_table(compute, 0, 0x1000);
                slow.set_table(compute, 1, 0x2000);
                slow.set_table(compute, 70, 0x7000);
                slow.set_view(compute, 3, 0x3000_0000);
                slow.set_constants(compute, 5, &[11, 22, 33], 0);
            }
            {
                let _g = crate::pm4_fast::TestGuard::set(true);
                fast.set_table(compute, 0, 0x1000);
                fast.set_table(compute, 1, 0x2000);
                fast.set_table(compute, 70, 0x7000);
                fast.set_view(compute, 3, 0x3000_0000);
                fast.set_constants(compute, 5, &[11, 22, 33], 0);
            }
            for slot in [0u8, 1, 2, 3, 5, 63, 70] {
                let s_t = {
                    let _g = crate::pm4_fast::TestGuard::set(false);
                    slow.root_table(compute, slot)
                };
                let f_t = {
                    let _g = crate::pm4_fast::TestGuard::set(true);
                    fast.root_table(compute, slot)
                };
                assert_eq!(s_t, f_t, "compute={compute} slot={slot} root_table mismatch");
                let s_v = {
                    let _g = crate::pm4_fast::TestGuard::set(false);
                    slow.root_view_addr(compute, slot)
                };
                let f_v = {
                    let _g = crate::pm4_fast::TestGuard::set(true);
                    fast.root_view_addr(compute, slot)
                };
                assert_eq!(s_v, f_v, "compute={compute} slot={slot} root_view_addr mismatch");
                let s_c = {
                    let _g = crate::pm4_fast::TestGuard::set(false);
                    slow.root_constants(compute, slot).map(|c| c.to_vec())
                };
                let f_c = {
                    let _g = crate::pm4_fast::TestGuard::set(true);
                    fast.root_constants(compute, slot).map(|c| c.to_vec())
                };
                assert_eq!(s_c, f_c, "compute={compute} slot={slot} root_constants mismatch");
            }
        }

        // `clear_fresh_mru` clears cached entries so `replay` / `tables_done` cannot serve stale slots.
        let mut state = State::default();
        let key = (0x5000, 4, 0xabcd, false);
        state.fast_mut().store_fresh_mru(crate::pm4_fast::FreshMruEntry {
            key,
            first: 12,
            epoch: 9,
            plan: 0x100,
            tested_depth: 0,
            direct_len: 0,
            stores: false,
            marked: false,
            depth: false,
        });
        assert_eq!(
            state.fast.as_deref().unwrap().lookup_fresh_mru(key, 9, 0x100, 0, 0, false, false),
            Some((12, false))
        );
        state.fast_mut().clear_fresh_mru();
        assert_eq!(
            state.fast.as_deref().unwrap().lookup_fresh_mru(key, 9, 0x100, 0, 0, false, false),
            None
        );
    }
}

#[cfg(test)]
mod cpu_list_refresh_draw {
    use super::{ResourceType, SameEntry, SameEntryCache};
    use std::time::Instant;

    #[test]
    fn same_entry_cache_equivalence_and_bench() {
        let mut cache = SameEntryCache::new();
        let kinds = [
            ResourceType::Cbv,
            ResourceType::Srv,
            ResourceType::Uav,
            ResourceType::Sampler,
            ResourceType::Other(7),
        ];
        // Epoch 0 must never produce hits.
        let k0: SameEntry = (0x1000, 0x2000, ResourceType::Srv, [1, 2, 3, 4], 0, 0);
        cache.store(0, k0, true);
        assert_eq!(cache.lookup(0, &k0), None);

        // Verify store, lookup, overwrite, and O(1) epoch invalidation.
        let mut entries: Vec<(SameEntry, bool)> = Vec::with_capacity(200);
        for i in 0..200usize {
            let key: SameEntry = (
                0x1_0000_0000 + (i as u64) * 32,
                0x7ff0_0000 + (i % 4) * 0x1000,
                kinds[i % kinds.len()],
                [i as u64, (i as u64).wrapping_mul(17), 0xdead_beef, (i & 7) as u64],
                if i % 9 == 0 { 0xabcd } else { 0 },
                0,
            );
            let depth = i % 3 == 0;
            entries.push((key, depth));
            cache.store(1, key, depth);
        }
        let mut hits = 0usize;
        for &(key, depth) in &entries {
            if let Some(got) = cache.lookup(1, &key) {
                assert_eq!(got, depth, "SameEntryCache returned wrong depth bit");
                hits += 1;
            }
            // Different epoch must immediately miss without clearing array.
            assert_eq!(cache.lookup(2, &key), None);
        }
        assert!(hits >= 170, "expected >=85% hit rate on 200 distinct entries in 2-way 512-slot cache, got {hits}/200");

        // Overwrite existing key in same epoch.
        let (first_key, first_depth) = entries[0];
        cache.store(1, first_key, !first_depth);
        assert_eq!(cache.lookup(1, &first_key), Some(!first_depth));

        // Bumping `alias_cast_gen` (field 5) must miss even at the same epoch.
        let bumped_key: SameEntry = (first_key.0, first_key.1, first_key.2, first_key.3, first_key.4, 1);
        assert_eq!(cache.lookup(1, &bumped_key), None);

        // Microbenchmark: 200 entries x 20 lookups/entry/epoch x 400 epochs
        // comparing legacy linear `Vec::iter().find` vs O(1) `SameEntryCache`.
        const EPOCHS: u64 = 400;
        let t_old = Instant::now();
        let mut old_hits = 0usize;
        let mut vec_seen: Vec<(SameEntry, bool)> = Vec::with_capacity(256);
        for ep in 1..=EPOCHS {
            let _ = ep;
            vec_seen.clear();
            for &(key, depth) in &entries {
                vec_seen.push((key, depth));
            }
            for _ in 0..20 {
                for &(key, _) in &entries {
                    if vec_seen.iter().find(|(k, _)| k == &key).is_some() {
                        old_hits += 1;
                    }
                }
            }
        }
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0;

        let t_new = Instant::now();
        let mut new_hits = 0usize;
        for ep in 10..10 + EPOCHS {
            for &(key, depth) in &entries {
                cache.store(ep, key, depth);
            }
            for _ in 0..20 {
                for &(key, _) in &entries {
                    if cache.lookup(ep, &key).is_some() {
                        new_hits += 1;
                    }
                }
            }
        }
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box((old_hits, new_hits));
        let speedup = old_ms / new_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh same_entry (200 entries x 20 x {EPOCHS} epochs): legacy={old_ms:.3} ms, fast={new_ms:.3} ms ({speedup:.2}x speedup)"
        );
        assert!(new_ms < old_ms, "expected SameEntryCache ({new_ms:.3} ms) < legacy Vec ({old_ms:.3} ms)");
    }

    #[test]
    fn wave_a2_deferred_unclamp_and_bake_inline_and_fresh_cbv_invalidation() {
        use super::{bake_inline_other_bytes_eligible, take_ready_unclamps, FreshTable, State};

        // 1. Deferred `LevelMove::More` unclamp waits strictly until `after <= finished`.
        let mut pending = vec![
            (10u64, 0x100usize, 0u32, 0xaaaa_0000u64),
            (12u64, 0x200usize, 2u32, 0xbbbb_0000u64),
            (8u64, 0x300usize, 0u32, 0xcccc_0000u64),
        ];
        assert!(take_ready_unclamps(&mut pending, 7).is_empty());
        assert_eq!(pending.len(), 3);
        let ready_at_10 = take_ready_unclamps(&mut pending, 10);
        assert_eq!(
            ready_at_10,
            vec![(0x100, 0, 0xaaaa_0000), (0x300, 0, 0xcccc_0000)]
        );
        assert_eq!(pending, vec![(12, 0x200, 2, 0xbbbb_0000)]);
        let ready_at_12 = take_ready_unclamps(&mut pending, 12);
        assert_eq!(ready_at_12, vec![(0x200, 2, 0xbbbb_0000)]);
        assert!(pending.is_empty());

        // 2. Decoration bake inline eligibility: only already-shown non-aliased
        // `title_written` `other_bytes` sources bypass `bake_list` / `execute_sync_internal`.
        assert!(bake_inline_other_bytes_eligible(true, true, false, false, true, false, false));
        assert!(!bake_inline_other_bytes_eligible(false, true, false, false, true, false, false));
        assert!(!bake_inline_other_bytes_eligible(true, false, false, false, true, false, false));
        assert!(!bake_inline_other_bytes_eligible(true, true, true, false, true, false, false));
        assert!(!bake_inline_other_bytes_eligible(true, true, false, true, true, false, false));
        assert!(!bake_inline_other_bytes_eligible(true, true, false, false, false, false, false));
        assert!(!bake_inline_other_bytes_eligible(true, true, false, false, true, true, false));
        assert!(!bake_inline_other_bytes_eligible(true, true, false, false, true, false, true));

        // 3. `State::copied()` invalidates CBV-bearing `fresh_tables`, `fresh_mru`, and `root_cbv_epoch`,
        // while keeping non-CBV dynamic tables intact.
        let mut state = State::default();
        let cbv_key = (0x1000u64, 4u32, 0x1111u64, false);
        let srv_key = (0x2000u64, 4u32, 0x2222u64, false);
        state.fresh_tables.insert(
            cbv_key,
            FreshTable { first: 16, has_cbv: true, epoch: 5, ready: Vec::new() },
        );
        state.fresh_tables.insert(
            srv_key,
            FreshTable { first: 32, has_cbv: false, epoch: 5, ready: Vec::new() },
        );
        {
            let fast = state.fast_mut();
            fast.store_fresh_mru(crate::pm4_fast::FreshMruEntry {
                key: cbv_key,
                first: 16,
                epoch: 5,
                plan: 1,
                tested_depth: 0,
                direct_len: 0,
                stores: false,
                marked: false,
                depth: false,
            });
            fast.root_cbv_epoch = 5;
        }
        state.copied();
        assert!(!state.fresh_tables.contains_key(&cbv_key));
        assert!(state.fresh_tables.contains_key(&srv_key));
        let fast = state.fast.as_deref().unwrap();
        assert_eq!(fast.lookup_fresh_mru(cbv_key, 5, 1, 0, 0, false, false), None);
        assert_eq!(fast.root_cbv_epoch, 0);
    }
}
