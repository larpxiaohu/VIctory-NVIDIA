//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]):
/// `VICTORY_SEND_SPARE_MB=<n>` MiB when set (upstream 158d3177 keeps 128 of
/// the PC's memory, 64 of the card's, on a PC under 24 GiB); unset, 256 of
/// the card's or 768 of the PC's, as before. Enforced when a submission
/// gives its memory back ([`give_back`], under [`SPARE`]'s lock alone):
/// past it the largest spares are let go. When it bites, a submission
/// larger than every spare makes a buffer anew (on the submitting thread,
/// [`memory`]). Not measured.
fn kept() -> u64 {
    static KEPT: OnceLock<u64> = OnceLock::new();
    *KEPT.get_or_init(|| {
        kept_from(on_card(), std::env::var("VICTORY_SEND_SPARE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()))
    })
}

fn kept_from(on_card: bool, asked_mb: Option<u64>) -> u64 {
    match asked_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if on_card => 256 << 20,
        None => 768 << 20,
    }
}

/// The bytes the spares hold now and how many there are (for the memory
/// line); `None` while a submission holds the lock.
pub(super) fn spare_bytes() -> Option<(u64, usize)> {
    let spare = SPARE.try_lock().ok()?;
    Some((spare.iter().map(|m| m.size).sum(), spare.len()))
}

/// Under the PC's memory pressure, with `VICTORY_STAGING_OWN=1`
/// ([`crate::pool::staging_own`]): the spares down to a hot floor of
/// [`TRIM_FLOOR`], all gone when commit is critical (upstream 158d3177's
/// `send::trim`). The largest go first ([`give_back`] keeps them largest
/// first). Each was given back after its submission ran, so nothing on the
/// card reads it; they are let go outside the lock. Called by the sweep
/// with the copy sources' trims; takes only [`SPARE`]'s lock.
pub(super) fn trim() {
    trim_to_floor(trim_floor(crate::residency::critical_commit()));
}

/// Trims [`SPARE`] down to `floor` bytes (dropping excess outside the lock).
pub(super) fn trim_to_floor(floor: u64) -> u64 {
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_to(&mut spare, floor, |m| m.size)
    };
    let bytes: u64 = freed.iter().map(|m| m.size).sum();
    sweeper::drop_paced("the pressure trims", freed, 2);
    bytes
}

/// Drops all spare send buffers to reclaim commit charge on OOM retry.
pub(super) fn trim_all() -> u64 {
    trim_to_floor(0)
}

/// The bytes of spares a trim keeps: none while commit is critical.
const TRIM_FLOOR: u64 = 16 << 20;

fn trim_floor(critical: bool) -> u64 {
    if critical { 0 } else { TRIM_FLOOR }
}

/// Takes items from the front of `kept` until their sizes sum to `floor` or
/// less; what was taken, to let go of.
fn trim_to<T>(kept: &mut Vec<T>, floor: u64, size: impl Fn(&T) -> u64) -> Vec<T> {
    let mut total: u64 = kept.iter().map(&size).sum();
    let mut freed = Vec::new();
    while total > floor && !kept.is_empty() {
        let item = kept.remove(0);
        total -= size(&item);
        freed.push(item);
    }
    freed
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Whether submission send buffers use CPU write-back (`L0`) memory instead of
/// write-combined upload memory (`VICTORY_SEND_WB=1`; off by default). Large
/// send buffers (16–64 MiB) can evict hotter CPU working sets from L3 when
/// write-back cached, so write-combined upload memory remains the default.
fn writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_WB").is_some_and(|v| v == "1"))
}

/// The least send memory allocated for a submission.
const LEAST: u64 = 8 << 20;
/// Minimum buffer size allocated for a single chunked submission
/// (`VICTORY_SEND_CHUNKS=1`): right-sizes normal ~0.1-4 MiB gameplay
/// submissions into 2/4/8/16/32 MiB power-of-two buckets instead of demanding
/// 32 MiB for every submission (which caused 4x fewer buffers to fit in
/// `VICTORY_SEND_SPARE_MB=128` -> ~100 x 32 MiB/s alloc/free churn).
const CHUNK_LEAST: u64 = 2 << 20;
/// Above this size, `VICTORY_SEND_MOST_MB` rounds in linear 64 MiB steps
/// instead of powers of two so a 128–192 MiB cap does not double to 256 MiB.
const STEP_ABOVE: u64 = 64 << 20;

/// The most send memory one buffer of a submission's sends is made at
/// (`VICTORY_SEND_MOST_MB`, in MiB, at least 8; unset or `0`: off).
///
/// Sequential piece slicing ported from Darner `c772fc6` (`infamous20x`,
/// GPL-3.0-or-later): at world entry a single submission can send 1.2–2.0 GiB
/// in one buffer. When set, any submission planning past `budget` is cut
/// ([`cut`]) into disjoint pieces sent sequentially through one reused buffer
/// of at most `budget` bytes ([`Own::in_pieces`]); gameplay/spin frames
/// (~1–34 MiB) stay well below `128 MiB` so slicing never triggers during play
/// and `SPARE` keeps its full hot working set without trimming.
fn most() -> Option<u64> {
    static MOST: OnceLock<Option<u64>> = OnceLock::new();
    *MOST.get_or_init(|| {
        let most = most_from(std::env::var("VICTORY_SEND_MOST_MB").ok().as_deref());
        if let Some(budget) = most {
            tracing::info!(
                budget_mib = budget >> 20,
                made_mib = made_for_with(budget, true) >> 20,
                "a submission's sends go in pieces through one buffer of at most this (VICTORY_SEND_MOST_MB)"
            );
        }
        most
    })
}

/// The allocation size [`memory`] creates for `size` planned bytes.
/// Unset `VICTORY_SEND_MOST_MB` preserves exact power-of-two sizing; when set,
/// uses power-of-two up to 64 MiB and 64 MiB linear steps above 64 MiB.
fn made_for_with(size: u64, linear_above_64: bool) -> u64 {
    let size = size.max(LEAST);
    if linear_above_64 && size > STEP_ABOVE {
        size.next_multiple_of(STEP_ABOVE)
    } else {
        size.next_power_of_two()
    }
}

fn made_for(size: u64) -> u64 {
    made_for_with(size, most().is_some())
}

/// [`most`] from the switch's value: the MiB count (at least [`LEAST`]'s),
/// as a [`budget`]; `None` when unset, `0` or unreadable.
fn most_from(value: Option<&str>) -> Option<u64> {
    let mib: u64 = value?.trim().parse().ok()?;
    if mib == 0 {
        return None;
    }
    Some(budget(mib.saturating_mul(1 << 20).max(LEAST)))
}

/// The bytes a piece may plan so that [`made_for_with`]`(_, true)` allocates
/// at most `most` bytes (`most` is at least [`LEAST`]).
fn budget(most: u64) -> u64 {
    let most = most.max(LEAST);
    if most <= STEP_ABOVE {
        1u64 << most.ilog2()
    } else {
        most - (most % STEP_ABOVE)
    }
}

/// Whether a submission's sends may go in pieces, and once they may, [`Ahead`]
/// is ready.
fn may_cut(host: &Host) -> bool {
    !upcheck::on()
        && !(relay() && relay_copy() && host.relay_copying().is_none())
        && ahead_ready(host)
}

/// A long run is cut where a piece is full only if both parts are at least
/// this long (so that both stay copies, and no piece ends in crumbs);
/// otherwise the run starts the next piece.
const CUT_LEAST: usize = 64 << 10;

/// One piece of a submission's sends ([`cut`]): of each copy (in the order
/// of the dirty list), the ranges this piece sends.
#[derive(Debug, Default, PartialEq)]
struct Piece {
    ranges: Vec<(usize, usize)>,
    /// Copy `i`'s ranges end at `ends[i]` in `ranges` (and begin where copy
    /// `i - 1`'s end). One for each copy.
    ends: Vec<usize>,
    /// The send memory its layout uses ([`lay`] with `u64::MAX`).
    used: u64,
}

impl Piece {
    /// Copy `i`'s ranges in this piece.
    fn of(&self, i: usize) -> &[(usize, usize)] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.ranges[start..self.ends[i]]
    }

    /// Each copy's ranges in this piece, for [`lay`] / [`lay_fast`] / [`lay_mt`].
    fn copies(&self) -> impl ExactSizeIterator<Item = &[(usize, usize)]> {
        (0..self.ends.len()).map(|i| self.of(i))
    }

    /// Copy `i`'s ranges come next: those before it end where the ranges do.
    fn reach(&mut self, i: usize) {
        if self.ends.len() < i {
            self.ends.resize(i, self.ranges.len());
        }
    }

    /// The piece is full (or the last): every copy has its end.
    fn close(mut self, copies: usize, used: u64) -> Self {
        self.reach(copies);
        self.used = used;
        self
    }
}

/// Cuts what copies send (each one's ranges, in order and apart, as the
/// dirty list holds them) into pieces whose layouts use at most `budget` bytes
/// of send memory each.
fn cut<'a>(dirty: impl ExactSizeIterator<Item = &'a [(usize, usize)]>, budget: u64) -> Vec<Piece> {
    let copies = dirty.len();
    let mut pieces = Vec::new();
    let mut piece = Piece::default();
    let (mut done, mut runs, mut words) = (0u64, 0u64, 0u64);
    let pairs = |words: u64| (words * 8).next_multiple_of(16);
    for (i, ranges) in dirty.enumerate() {
        for &(a, b) in ranges {
            let mut a = a;
            while a < b {
                let len = b - a;
                let used = done + runs + pairs(words);
                let empty = piece.ranges.is_empty();
                let take = if short(a, len) {
                    let w = (len / 4) as u64;
                    (done + runs + pairs(words + w) <= budget || empty).then(|| {
                        words += w;
                        len
                    })
                } else {
                    let need = (len as u64).next_multiple_of(16);
                    let room = budget.saturating_sub(used);
                    if need <= room {
                        runs += need;
                        Some(len)
                    } else if (room as usize >= CUT_LEAST && len - room as usize >= CUT_LEAST) || empty {
                        let part = (room as usize).min(len);
                        runs += (part as u64).next_multiple_of(16);
                        Some(part)
                    } else {
                        None
                    }
                };
                match take {
                    Some(n) => {
                        piece.reach(i);
                        piece.ranges.push((a, a + n));
                        a += n;
                    }
                    None => {
                        pieces.push(std::mem::take(&mut piece).close(copies, used));
                        (done, runs, words) = (0, 0, 0);
                    }
                }
            }
        }
        done += runs + pairs(words);
        (runs, words) = (0, 0);
    }
    if !piece.ranges.is_empty() || pieces.is_empty() {
        pieces.push(piece.close(copies, done));
    }
    pieces
}

/// Since the last sweep, of submissions whose sends went in pieces:
/// submissions, pieces, bytes planned, microseconds waited for the card,
/// largest buffer's bytes.
static PIECES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Logs piece-send counts once per sweep if any submission was cut.
pub(super) fn report_pieces() {
    let [submissions, pieces, bytes, waited, largest] =
        std::array::from_fn(|i| PIECES[i].swap(0, Ordering::Relaxed));
    if submissions > 0 {
        tracing::info!(
            submissions,
            pieces,
            mb = format_args!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
            waited_ms = format_args!("{:.1}", waited as f64 / 1000.0),
            buffer_mb = largest >> 20,
            "submission sends sliced into pieces (VICTORY_SEND_MOST_MB)"
        );
    }
}

/// Dedicated list and fence used to submit earlier pieces of a sliced
/// submission directly to `host.queue` (`Own::in_pieces`).
struct Ahead {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
}

// SAFETY: free-threaded D3D12 objects, used by one thread at a time under `AHEAD`.
unsafe impl Send for Ahead {}

/// [`Ahead`], made at the first submission cut ([`ahead_ready`]); `Some(None)`
/// if it could not be made, and then no submission is cut.
static AHEAD: Mutex<Option<Option<Ahead>>> = Mutex::new(None);

/// Whether [`Ahead`] is ready (made now if not tried yet).
fn ahead_ready(host: &Host) -> bool {
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    ahead
        .get_or_insert_with(|| {
            // SAFETY: plain object creation.
            let made = unsafe {
                (|| -> windows::core::Result<Ahead> {
                    let allocator: ID3D12CommandAllocator =
                        host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                    let list: ID3D12GraphicsCommandList =
                        host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                    list.Close()?;
                    let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    Ok(Ahead { allocator, list, fence, value: 0 })
                })()
            };
            match made {
                Ok(ahead) => {
                    name(&ahead.list, || "victory: pieces of a submission's sends".into());
                    Some(ahead)
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "no list for pieces of a submission's sends: they stay whole"
                    );
                    None
                }
            }
        })
        .is_some()
}

/// Bytes needed by chunk `index` of `count` for a layout of `laid_at` bytes
/// with chunk stride `chunk`: full `chunk` for prefix chunks, exact tail bytes
/// for the last (or sole) chunk.
fn chunk_need(laid_at: u64, chunk: u64, index: u64, count: u64) -> u64 {
    if index + 1 < count {
        chunk
    } else {
        laid_at.saturating_sub(index.saturating_mul(chunk)).max(1)
    }
}

/// Power-of-two buffer allocation size for a chunked send slice (`2 MiB..=chunk`).
fn made_for_chunk(need: u64, chunk: u64) -> u64 {
    need.max(CHUNK_LEAST).next_power_of_two().min(chunk)
}

/// Best-fit index in `spare` whose size is `>= need` and (when `max_reuse` is
/// set) `<= cap` so small submissions do not steal large warm spares.
fn spare_fit_in<T>(
    spare: &[T],
    need: u64,
    max_reuse: Option<u64>,
    size_of: impl Fn(&T) -> u64,
) -> Option<usize> {
    spare
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            let s = size_of(m);
            s >= need && max_reuse.is_none_or(|cap| s <= cap)
        })
        .min_by_key(|(_, m)| size_of(m))
        .map(|(i, _)| i)
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    memory_sized(host, size, made_for(size), None)
}

fn memory_chunk(host: &Host, need: u64, chunk: u64) -> Option<Memory> {
    let alloc = made_for_chunk(need, chunk);
    let max_reuse = Some(alloc.saturating_mul(2).max(LEAST).min(chunk));
    memory_sized(host, need, alloc, max_reuse)
}

fn memory_sized(host: &Host, need: u64, alloc_size: u64, max_reuse: Option<u64>) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = spare_fit_in(spare.as_slice(), need, max_reuse, |m| m.size) {
            return Some(spare.swap_remove(i));
        }
    }
    let size = alloc_size;
    let alloc = || {
        let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
        match mapped {
            Some(made) => Some(made),
            None if writeback() => host.writeback_upload_buffer(size).or_else(|| host.upload_buffer(size)),
            None => host.upload_buffer(size),
        }
    };
    let (buffer, data) = match alloc() {
        Some(made) => made,
        None => {
            // Reclaim idle spares and retry once before failing the send.
            if crate::host::reclaim_for_commit() > 0 {
                alloc()?
            } else {
                return None;
            }
        }
    };
    name(&buffer, || "bytes a submission sends up".into());
    // SAFETY: a live upload/card buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Memory {
        buffer,
        data: data as usize,
        gpu,
        size,
    })
}

/// Retention ceiling for a single returned buffer when `VICTORY_SEND_MOST_MB`
/// is set (`None` when unset = unchanged). Keeps >= 128 MiB hot floor so
/// steady gameplay/spin buffers are never evicted.
fn retain_item_cap(most_budget: Option<u64>) -> Option<u64> {
    most_budget.map(|cap| made_for_with(cap, true).max(128 << 20))
}

/// Evicts excess spare buffers past `limit`, keeping `spare` sorted descending
/// by size so [`trim`] still drops the largest first:
/// 1. Oversized buffers (`> hot_cap`), largest first.
/// 2. Duplicate sizes (`count >= 2`), largest duplicate first, preserving one
///    warm singleton per hot size class `<= hot_cap`.
/// 3. Largest remaining buffer if unique hot sizes alone exceed `limit`.
fn trim_excess<T>(spare: &mut Vec<T>, limit: u64, hot_cap: u64, size_of: impl Fn(&T) -> u64) -> Vec<T> {
    spare.sort_by_key(|m| std::cmp::Reverse(size_of(m)));
    let mut total: u64 = spare.iter().map(&size_of).sum();
    let mut evicted = Vec::new();
    while total > limit && !spare.is_empty() {
        let pick = if size_of(&spare[0]) > hot_cap {
            0
        } else {
            (0..spare.len().saturating_sub(1))
                .find(|&i| size_of(&spare[i]) == size_of(&spare[i + 1]))
                .unwrap_or(0)
        };
        let item = spare.remove(pick);
        total -= size_of(&item);
        evicted.push(item);
    }
    evicted
}

fn hot_spare_cap() -> u64 {
    if chunks() { chunk_bytes() } else { STEP_ABOVE }
}

/// The submission has run.
pub(super) fn give_back(sends: Sends) {
    let item_cap = retain_item_cap(most());
    let limit = kept();
    let hot_cap = hot_spare_cap();
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = Vec::new();
        for m in sends.0 {
            if item_cap.is_some_and(|cap| m.size > cap) {
                freed.push(m);
            } else {
                spare.push(m);
            }
        }
        freed.extend(trim_excess(&mut *spare, limit, hot_cap, |m| m.size));
        freed
    };
    drop(freed);
}

/// As [`give_back`], moving excess [`Memory`] buffers into `excess` instead
/// of dropping them (`D3DKMTDestroyAllocation2`) while holding `SPARE`'s lock
/// (`VICTORY_RELAY_HITCH_FIX=1` or `VICTORY_REMAP_FAST=1`).
pub(super) fn give_back_deferred(sends: Sends, excess: &mut Vec<Memory>) {
    let item_cap = retain_item_cap(most());
    let limit = kept();
    let hot_cap = hot_spare_cap();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    for m in sends.0 {
        if item_cap.is_some_and(|cap| m.size > cap) {
            excess.push(m);
        } else {
            spare.push(m);
        }
    }
    excess.extend(trim_excess(&mut *spare, limit, hot_cap, |m| m.size));
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, where in the
/// memory, bytes), and its pairs (where in the memory, how many), in pieces
/// that each lie in one chunk ([`chunks`]; without it, in one piece each).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: Vec<(u64, u32)>,
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Vec<Memory>,
    /// The bytes of each of `memory` that are laid out ([`Place`]).
    chunk: u64,
    copies: Vec<Copy>,
    /// When sliced into multiple pieces (`VICTORY_SEND_MOST_MB`), total bytes
    /// sent per dirty entry across ALL pieces so `copy_bytes()` stays exact.
    piece_bytes: Vec<u64>,
    used: u64,
}

/// What a submission's sends came from, kept until it has run.
pub(super) struct Sends(Vec<Memory>);

/// Whether a submission's sends go in chunks of [`chunk_bytes`], each a
/// spare or made anew, instead of one buffer of the next power of two
/// (`VICTORY_SEND_CHUNKS=1`; off by default, switchable with `VICTORY_AB`).
/// A large submission then takes the spares there are and makes only the
/// rest, and nothing is made for the doubling: the frame the world appears
/// sent some 1.4 GB in one submission, which made a buffer of 2 GiB,
/// resident before it was written, and let it go after (past
/// `VICTORY_SEND_SPARE_MB`).
fn chunks() -> bool {
    crate::asked_for!("VICTORY_SEND_CHUNKS")
}

/// A chunk's bytes: `VICTORY_SEND_CHUNK_MB=<n>` MiB (a power of two from 8
/// to 256), 32 unset.
fn chunk_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| chunk_from(std::env::var("VICTORY_SEND_CHUNK_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())))
}

#[cfg(test)]
thread_local! {
    /// A test's chunk bytes on its own thread (0: as the switch says).
    pub(super) static TEST_CHUNK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The chunk bytes a submission's sends are laid out in now: `u64::MAX`
/// without [`chunks`].
fn chunk_now() -> u64 {
    #[cfg(test)]
    if let n @ 1.. = TEST_CHUNK.get() {
        return n;
    }
    if chunks() { chunk_bytes() } else { u64::MAX }
}

fn chunk_from(asked_mb: Option<u64>) -> u64 {
    asked_mb.unwrap_or(32).clamp(8, 256).next_power_of_two() << 20
}

/// Lays out a submission's sends: nothing that one copy command or one
/// dispatch reads lies across a multiple of `chunk` bytes (a run longer
/// than what is left of a chunk is cut there).
struct Place {
    chunk: u64,
    at: u64,
}

impl Place {
    /// The bytes before the next chunk.
    fn room(&self) -> u64 {
        self.chunk - self.at % self.chunk
    }

    /// Where `n` bytes (a chunk's at most) go: at the next chunk if they do
    /// not fit in this one.
    fn put(&mut self, n: u64) -> u64 {
        debug_assert!(n <= self.chunk, "{n} bytes laid out in chunks of {}", self.chunk);
        if n > self.room() {
            self.at += self.room();
        }
        let at = self.at;
        self.at += n;
        at
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(16);
    }
}

/// A layout ([`Place`]): each copy's pieces; the pieces of work that store
/// pairs (which copy, its ranges, where their pairs go, whether all ranges
/// in the slice are short); bytes laid out, bytes of runs, words of pairs.
struct Laid<'a> {
    copies: Vec<Copy>,
    work: Vec<(usize, &'a [(usize, usize)], u64, bool)>,
    at: u64,
    run_bytes: u64,
    pair_words: u64,
}

fn lay<'a>(dirty: impl Iterator<Item = &'a [(usize, usize)]>, chunk: u64) -> Laid<'a> {
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut place = Place { chunk, at: 0 };
    let (mut copies, mut work) = (Vec::new(), Vec::new());
    let (mut run_bytes, mut pair_words) = (0u64, 0u64);
    for (which, ranges) in dirty.enumerate() {
        let mut runs = Vec::new();
        for &(mut a, b) in ranges.iter().filter(|r| !short(r)) {
            run_bytes += (b - a) as u64;
            while a < b {
                let n = ((b - a) as u64).min(place.room()) as usize;
                runs.push((a, place.at, n));
                place.at += n as u64;
                place.align();
                a += n;
            }
        }
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        for part in ranges.chunks(RUNS_AT_A_TIME) {
            let words = part.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum::<usize>() as u32;
            if words == 0 {
                continue;
            }
            let at = place.put(u64::from(words) * 8);
            work.push((which, part, at, false));
            pair_words += u64::from(words);
            // (Joined only inside one chunk: a piece that filled one ends on
            // its edge, and the next starts the next chunk.)
            match pairs.last_mut() {
                Some((was, n)) if *was + u64::from(*n) * 8 == at && at % chunk != 0 => *n += words,
                _ => pairs.push((at, words)),
            }
        }
        place.align();
        copies.push(Copy { runs, pairs });
    }
    Laid {
        copies,
        work,
        at: place.at,
        run_bytes,
        pair_words,
    }
}

/// Single-pass [`lay`] under `VICTORY_FAST_COPIES=1`: scans `ranges` once
/// instead of twice, producing bit-identical offsets and work slices while
/// noting chunks that contain only short ranges so scatter packing skips the
/// per-range `short` check.
fn lay_fast<'a>(dirty: impl Iterator<Item = &'a [(usize, usize)]>, chunk: u64) -> Laid<'a> {
    let mut place = Place { chunk, at: 0 };
    let (mut copies, mut work) = (Vec::new(), Vec::new());
    let (mut run_bytes, mut pair_words) = (0u64, 0u64);
    let mut long_buf: Vec<(usize, usize)> = Vec::new();
    let mut part_buf: Vec<(&'a [(usize, usize)], u32, bool)> = Vec::new();
    for (which, ranges) in dirty.enumerate() {
        long_buf.clear();
        part_buf.clear();
        for part in ranges.chunks(RUNS_AT_A_TIME) {
            let mut words = 0usize;
            let mut all_short = true;
            for &(a, b) in part {
                let len = b - a;
                if short(a, len) {
                    words += len >> 2;
                } else {
                    all_short = false;
                    long_buf.push((a, b));
                }
            }
            if words != 0 {
                part_buf.push((part, words as u32, all_short));
            }
        }
        let mut runs = Vec::with_capacity(long_buf.len());
        for &(mut a, b) in &long_buf {
            run_bytes += (b - a) as u64;
            while a < b {
                let n = ((b - a) as u64).min(place.room()) as usize;
                runs.push((a, place.at, n));
                place.at += n as u64;
                place.align();
                a += n;
            }
        }
        let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(part_buf.len().min(4));
        for &(part, words, all_short) in &part_buf {
            let at = place.put(u64::from(words) * 8);
            work.push((which, part, at, all_short));
            pair_words += u64::from(words);
            match pairs.last_mut() {
                Some((was, n)) if *was + u64::from(*n) * 8 == at && at % chunk != 0 => *n += words,
                _ => pairs.push((at, words)),
            }
        }
        place.align();
        copies.push(Copy { runs, pairs });
    }
    Laid {
        copies,
        work,
        at: place.at,
        run_bytes,
        pair_words,
    }
}

/// Parallel [`lay_fast`] under `VICTORY_COPIES_MT=1`: classifies chunks of
/// [`RUNS_AT_A_TIME_MT`] ranges across `crate::land::each_under` when there are
/// enough ranges (`>= 8_192`), then assigns [`Place`] offsets in exact
/// `(which, chunk)` order.
fn lay_mt<'a>(dirty: &[&'a [(usize, usize)]], chunk: u64) -> Laid<'a> {
    lay_mt_on(dirty, chunk, crate::land::under_threads_count(), crate::land::each_under)
}

fn lay_mt_on<'a>(
    dirty: &[&'a [(usize, usize)]],
    chunk: u64,
    workers: usize,
    each: impl Fn(usize, &(dyn Fn(usize) + Sync)),
) -> Laid<'a> {
    let total_ranges: usize = dirty.iter().map(|r| r.len()).sum();
    let mut flat: Vec<(usize, &'a [(usize, usize)])> = Vec::with_capacity(total_ranges / RUNS_AT_A_TIME_MT + dirty.len());
    for (which, &ranges) in dirty.iter().enumerate() {
        for part in ranges.chunks(RUNS_AT_A_TIME_MT) {
            flat.push((which, part));
        }
    }
    type ChunkClass = (Vec<(usize, usize)>, u32, bool);
    let classify = |part: &[(usize, usize)]| -> ChunkClass {
        let mut longs = Vec::new();
        let mut words = 0usize;
        let mut all_short = true;
        for &(a, b) in part {
            let len = b - a;
            if short(a, len) {
                words += len >> 2;
            } else {
                all_short = false;
                longs.push((a, b));
            }
        }
        (longs, words as u32, all_short)
    };
    let classified: Vec<ChunkClass> = if workers < 2 || total_ranges < 8_192 || flat.len() < 2 {
        flat.iter().map(|&(_, part)| classify(part)).collect()
    } else {
        let n_tasks = (workers * 2).min(flat.len());
        let task_len = flat.len().div_ceil(n_tasks);
        let n_tasks = flat.len().div_ceil(task_len);
        let slots: Vec<Mutex<Vec<ChunkClass>>> = (0..n_tasks).map(|_| Mutex::new(Vec::new())).collect();
        each(n_tasks, &|t| {
            let lo = t * task_len;
            let hi = (lo + task_len).min(flat.len());
            let mut local = Vec::with_capacity(hi - lo);
            for &(_, part) in &flat[lo..hi] {
                local.push(classify(part));
            }
            *slots[t].lock().unwrap_or_else(|e| e.into_inner()) = local;
        });
        let mut out = Vec::with_capacity(flat.len());
        for slot in slots {
            out.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        out
    };
    let mut place = Place { chunk, at: 0 };
    let mut copies: Vec<Copy> = Vec::with_capacity(dirty.len());
    let mut work: Vec<(usize, &'a [(usize, usize)], u64, bool)> = Vec::with_capacity(flat.len());
    let (mut run_bytes, mut pair_words) = (0u64, 0u64);
    let mut flat_idx = 0usize;
    for which in 0..dirty.len() {
        let start_idx = flat_idx;
        while flat_idx < flat.len() && flat[flat_idx].0 == which {
            flat_idx += 1;
        }
        let mut runs = Vec::new();
        for (longs, _, _) in &classified[start_idx..flat_idx] {
            for &(mut a, b) in longs {
                run_bytes += (b - a) as u64;
                while a < b {
                    let n = ((b - a) as u64).min(place.room()) as usize;
                    runs.push((a, place.at, n));
                    place.at += n as u64;
                    place.align();
                    a += n;
                }
            }
        }
        let mut pairs: Vec<(u64, u32)> = Vec::new();
        for idx in start_idx..flat_idx {
            let (_, words, all_short) = &classified[idx];
            let words = *words;
            if words == 0 {
                continue;
            }
            let at = place.put(u64::from(words) * 8);
            work.push((which, flat[idx].1, at, *all_short));
            pair_words += u64::from(words);
            match pairs.last_mut() {
                Some((was, n)) if *was + u64::from(*n) * 8 == at && at % chunk != 0 => *n += words,
                _ => pairs.push((at, words)),
            }
        }
        place.align();
        copies.push(Copy { runs, pairs });
    }
    Laid {
        copies,
        work,
        at: place.at,
        run_bytes,
        pair_words,
    }
}

/// 256-bit AVX2 direct write-combined scatter (`VICTORY_SUBMIT_HOTPATH_V2=1`):
/// interleaves 4 `[offset, word]` pairs (32 bytes = half a WC cache line) per
/// `_mm256_storeu_si256` directly into upload memory with no intermediate stack
/// copy and no `SFENCE`. Produces bit-identical bytes to [`scatter_direct_fast`].
///
/// # Safety
/// AVX2 available; `from` covers every offset in `ranges`; `to` has room for
/// every emitted `[u32; 2]` pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scatter_direct_avx2(from: usize, ranges: &[(usize, usize)], all_short: bool, to: usize) {
    use std::arch::x86_64::*;
    let mut dst = to as *mut u8;
    let step4 = _mm_setr_epi32(0, 4, 8, 12);
    for &(a, b) in ranges {
        let len = b - a;
        if !all_short && !short(a, len) {
            continue;
        }
        let mut offset = a;
        while offset + 16 <= b {
            // SAFETY: `[offset, offset + 16)` lies inside the CPU-side mapping,
            // and `dst` has room for 32 bytes (4 `[offset, word]` pairs).
            unsafe {
                let words = _mm_loadu_si128((from + offset) as *const __m128i);
                let offs = _mm_add_epi32(_mm_set1_epi32(offset as i32), step4);
                let lo = _mm_unpacklo_epi32(offs, words);
                let hi = _mm_unpackhi_epi32(offs, words);
                let pair32 = _mm256_set_m128i(hi, lo);
                _mm256_storeu_si256(dst.cast(), pair32);
                dst = dst.add(32);
            }
            offset += 16;
        }
        if offset + 8 <= b {
            // SAFETY: `[offset, offset + 8)` lies inside the CPU-side mapping,
            // and `dst` has room for 16 bytes (2 `[offset, word]` pairs).
            unsafe {
                let p = (from + offset) as *const u32;
                let w0 = p.read_unaligned();
                let w1 = p.add(1).read_unaligned();
                let pair16 = _mm_setr_epi32(offset as i32, w0 as i32, (offset + 4) as i32, w1 as i32);
                _mm_storeu_si128(dst.cast(), pair16);
                dst = dst.add(16);
            }
            offset += 8;
        }
        if offset < b {
            // SAFETY: `[offset, offset + 4)` lies inside the CPU-side mapping.
            unsafe {
                let word = ((from + offset) as *const u32).read_unaligned();
                dst.cast::<u64>()
                    .write_unaligned(u64::from(offset as u32) | (u64::from(word) << 32));
                dst = dst.add(8);
            }
        }
    }
}

/// Direct 8-byte write-combined scatter under `VICTORY_COPIES_MT=1`: skips the
/// per-range `short` predicate when `all_short` is set and unrolls 4 words
/// (32 bytes of sequential WC stores) per iteration, letting hardware WC
/// buffers combine stores without an intermediate stack copy or SFENCE.
///
/// # Safety
/// `from` covers every offset in `ranges`; `to` has room for every emitted
/// `[u32; 2]` pair.
unsafe fn scatter_direct_fast(from: usize, ranges: &[(usize, usize)], all_short: bool, to: usize) {
    let mut dst = to as *mut u64;
    for &(a, b) in ranges {
        let len = b - a;
        if !all_short && !short(a, len) {
            continue;
        }
        let mut offset = a;
        while offset + 16 <= b {
            // SAFETY: `[offset, offset + 16)` lies inside the CPU-side mapping,
            // and `dst` has room for 4 `[offset, word]` pairs.
            unsafe {
                let p = (from + offset) as *const u32;
                let w0 = p.read_unaligned();
                let w1 = p.add(1).read_unaligned();
                let w2 = p.add(2).read_unaligned();
                let w3 = p.add(3).read_unaligned();
                dst.write(u64::from(offset as u32) | (u64::from(w0) << 32));
                dst.add(1).write(u64::from((offset + 4) as u32) | (u64::from(w1) << 32));
                dst.add(2).write(u64::from((offset + 8) as u32) | (u64::from(w2) << 32));
                dst.add(3).write(u64::from((offset + 12) as u32) | (u64::from(w3) << 32));
                dst = dst.add(4);
            }
            offset += 16;
        }
        while offset < b {
            // SAFETY: `[offset, offset + 4)` lies inside the CPU-side mapping.
            unsafe {
                let word = ((from + offset) as *const u32).read_unaligned();
                dst.write(u64::from(offset as u32) | (u64::from(word) << 32));
                dst = dst.add(1);
            }
            offset += 4;
        }
    }
}

/// Packs `[offset, word]` pairs for a scatter chunk into a 512-byte
/// cache-line-aligned stack buffer and flushes sequentially to write-combined
/// upload memory (using streaming stores when `stream` is true).
///
/// # Safety
/// `from` covers every offset in `ranges`; `to` has room for every emitted
/// `[u32; 2]` pair.
unsafe fn scatter_buffered(from: usize, ranges: &[(usize, usize)], all_short: bool, to: usize, stream: bool) {
    #[repr(C, align(32))]
    struct Stage([u64; 64]);
    let mut stage = Stage([0u64; 64]);
    let mut count = 0usize;
    let mut dst = to as *mut u8;
    let flush = |dst: &mut *mut u8, buf: &[u64], n: usize| {
        if n == 0 {
            return;
        }
        let bytes = n * 8;
        // SAFETY: `dst` has room for all pairs and does not overlap `buf`.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if stream && bytes >= 256 {
                crate::safecopy::copy_to_wc_stream(*dst, buf.as_ptr().cast(), bytes);
            } else {
                std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), *dst, bytes);
            }
            #[cfg(not(target_arch = "x86_64"))]
            std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), *dst, bytes);
            *dst = (*dst).add(bytes);
        }
    };
    for &(a, b) in ranges {
        let len = b - a;
        if !all_short && !short(a, len) {
            continue;
        }
        let mut offset = a;
        while offset + 16 <= b {
            if count + 4 > 64 {
                flush(&mut dst, &stage.0, count);
                count = 0;
            }
            // SAFETY: `[offset, offset + 16)` lies inside the CPU-side mapping.
            unsafe {
                let p = (from + offset) as *const u32;
                let w0 = p.read_unaligned();
                let w1 = p.add(1).read_unaligned();
                let w2 = p.add(2).read_unaligned();
                let w3 = p.add(3).read_unaligned();
                *stage.0.get_unchecked_mut(count) = u64::from(offset as u32) | (u64::from(w0) << 32);
                *stage.0.get_unchecked_mut(count + 1) = u64::from((offset + 4) as u32) | (u64::from(w1) << 32);
                *stage.0.get_unchecked_mut(count + 2) = u64::from((offset + 8) as u32) | (u64::from(w2) << 32);
                *stage.0.get_unchecked_mut(count + 3) = u64::from((offset + 12) as u32) | (u64::from(w3) << 32);
            }
            count += 4;
            offset += 16;
        }
        while offset < b {
            if count == 64 {
                flush(&mut dst, &stage.0, count);
                count = 0;
            }
            // SAFETY: `[offset, offset + 4)` lies inside the CPU-side mapping.
            unsafe {
                let word = ((from + offset) as *const u32).read_unaligned();
                *stage.0.get_unchecked_mut(count) = u64::from(offset as u32) | (u64::from(word) << 32);
            }
            count += 1;
            offset += 4;
        }
    }
    flush(&mut dst, &stage.0, count);
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;
/// Finer scatter work chunks under `VICTORY_COPIES_MT=1` for better load balance across 8+ workers.
const RUNS_AT_A_TIME_MT: usize = 1024;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
const COPY_TASK_BYTES_MT: usize = 64 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;
const PARALLEL_COPY_MIN_BYTES_MT: u64 = 64 << 10;

/// Slices large copy runs into `task_bytes` pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~`task_bytes`
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks_with(moves: &[(usize, usize, usize)], task_bytes_cap: usize) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > task_bytes_cap {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, task_bytes_cap));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += task_bytes_cap;
            to += task_bytes_cap;
            len -= task_bytes_cap;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > task_bytes_cap {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
    (pieces, tasks)
}

#[cfg(test)]
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    pack_copy_tasks_with(moves, COPY_TASK_BYTES)
}

/// Packs `[offset, word]` pairs for a mirrorless (`VICTORY_NO_MIRROR=1`) scatter
/// chunk by reading each short run safely from title memory into a 512-byte
/// cache-line-aligned stack buffer and flushing sequentially to WC upload memory.
///
/// Uses `safecopy::copy_short_safe` (AVX2/SSE2 vector moves, avoiding per-range
/// `watch::changes()` `SeqCst` loads, `materialize`, and `rep movsb` startup
/// latency across ~55k short runs/frame) when soft views are absent and
/// `safecopy` is active, falling back cleanly to zero-initialized `copy_mapped`
/// on any unmapped or remapping page. Compatible with default,
/// `VICTORY_FAST_COPIES=1`, `VICTORY_COPIES_MT=1`, and `VICTORY_SEND_MOST_MB`.
///
/// # Safety
/// Every offset in `ranges` lies inside `shadow`; `to` has room for every
/// emitted `[u32; 2]` pair; the caller holds `shadow.mirror_read_guard()`.
unsafe fn scatter_mirrorless(
    shadow: &Shadow,
    ranges: &[(usize, usize)],
    all_short: bool,
    to: usize,
    stream: bool,
) -> u64 {
    #[repr(C, align(32))]
    struct Stage([u64; 64]);
    let mut stage = Stage([0u64; 64]);
    let mut count = 0usize;
    let mut dst = to as *mut u8;
    let mut bytes_read = 0u64;
    let flush = |dst: &mut *mut u8, buf: &[u64], n: usize| {
        if n == 0 {
            return;
        }
        let bytes = n * 8;
        // SAFETY: `dst` has room for all pairs and does not overlap `buf`.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if stream && bytes >= 256 {
                crate::safecopy::copy_to_wc_stream(*dst, buf.as_ptr().cast(), bytes);
            } else {
                std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), *dst, bytes);
            }
            #[cfg(not(target_arch = "x86_64"))]
            std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), *dst, bytes);
            *dst = (*dst).add(bytes);
        }
    };
    let fast_safe = crate::watch::soft().is_none() && crate::safecopy::on();
    let title_start = shadow.span().0 as usize;
    let mut words = [0u8; SHORT];
    for &(a, b) in ranges {
        let len = b - a;
        if !all_short && !short(a, len) {
            continue;
        }
        let src = (title_start + a) as *const u8;
        // SAFETY: `len <= SHORT`, `[a, b)` lies inside `shadow`, mirror guard held.
        if !fast_safe || !unsafe { crate::safecopy::copy_short_safe(words.as_mut_ptr(), src, len) } {
            // Zero `words[..len]` before fallback so unmapped title pages yield
            // deterministic zeros rather than stale bytes from a previous range.
            words[..len].fill(0);
            crate::host::copy_mapped(words.as_mut_ptr(), src, len, false);
        }
        bytes_read += len as u64;
        for offset in (a..b).step_by(4) {
            if count == 64 {
                flush(&mut dst, &stage.0, count);
                count = 0;
            }
            let k = offset - a;
            let word = u32::from_le_bytes([words[k], words[k + 1], words[k + 2], words[k + 3]]);
            // SAFETY: `count < 64`.
            unsafe {
                *stage.0.get_unchecked_mut(count) = u64::from(offset as u32) | (u64::from(word) << 32);
            }
            count += 1;
        }
    }
    flush(&mut dst, &stage.0, count);
    if stream {
        crate::safecopy::stream_fence();
    }
    bytes_read
}

/// Copies a long mirrorless run `[from, from + len)` from title memory into
/// mapped upload memory `to`. Uses fast fault-safe copy (with 4 KiB staged
/// AVX2 non-temporal WC streaming when `use_stream && len >= 256`), falling
/// back to zero-initialized `copy_mapped` if any source page is unmapped or
/// remapping.
///
/// # Safety
/// `[to, to + len)` is a disjoint writable slice inside mapped send memory.
#[inline]
unsafe fn copy_title_run(from: usize, to: usize, len: usize, use_stream: bool, fast_safe: bool) {
    if !fast_safe {
        // SAFETY: `[to, to + len)` is writable mapped send memory; zero before
        // fallback so reused upload buffers never leak prior piece bytes on
        // unmapped title pages.
        unsafe { std::ptr::write_bytes(to as *mut u8, 0, len) };
        crate::host::copy_mapped(to as *mut u8, from as *const u8, len, false);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_stream && len >= 256 {
        #[repr(C, align(32))]
        struct Buf([u8; 4096]);
        let mut buf = Buf([0u8; 4096]);
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(buf.0.len());
            let src = (from + off) as *const u8;
            if !unsafe { crate::safecopy::copy(buf.0.as_mut_ptr(), src, n) } {
                buf.0[..n].fill(0);
                crate::host::copy_mapped(buf.0.as_mut_ptr(), src, n, false);
            }
            // SAFETY: `[to + off, to + off + n)` is a disjoint slice of upload memory.
            unsafe { crate::safecopy::copy_to_wc_stream((to + off) as *mut u8, buf.0.as_ptr(), n) };
            off += n;
        }
        return;
    }
    if !unsafe { crate::safecopy::copy(to as *mut u8, from as *const u8, len) } {
        // SAFETY: `[to, to + len)` is writable mapped send memory.
        unsafe { std::ptr::write_bytes(to as *mut u8, 0, len) };
        crate::host::copy_mapped(to as *mut u8, from as *const u8, len, false);
    }
}

/// Fills mapped send memory (`data(offset)`) with a laid-out batch (`laid`),
/// preserving `VICTORY_FAST_COPIES=1` / `VICTORY_COPIES_MT=1`, AVX2 WC
/// streaming stores, and `VICTORY_NO_MIRROR=1` lazy-mirror safety for BOTH
/// whole submissions and sliced `VICTORY_SEND_MOST_MB` pieces.
///
/// Acquires shared `mirror_read_guard`s ONLY for active lazy-mirror shadows in
/// strictly sorted, deduplicated `shadow.id()` order, and drops all guards on
/// return (never held across `Own::in_pieces` GPU fence waits).
///
/// # Safety
/// Every offset in `laid` lies inside the mapped send memory returned by `data`,
/// and every range lies inside copy `i`'s mapped CPU side or title span.
unsafe fn fill_laid<'a>(
    laid: &Laid<'a>,
    dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
    data: impl Fn(u64) -> usize,
    fast: bool,
    mt: bool,
) {
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    // Hold shared mirror guards in sorted, deduplicated `shadow.id()` order for
    // active lazy-mirror shadows only so `release_mirror_lazy` / `revive_mirror`
    // cannot toggle `self.data` mid-copy. Zero allocations / zero locks when
    // `VICTORY_NO_MIRROR` is off.
    let mut order: Vec<usize> = dirty
        .iter()
        .enumerate()
        .filter_map(|(i, (s, _))| {
            let active = laid.copies.get(i).is_some_and(|c| !c.runs.is_empty() || !c.pairs.is_empty());
            (active && s.is_lazy_mirror()).then_some(i)
        })
        .collect();
    if order.len() > 1 {
        order.sort_unstable_by_key(|&i| dirty[i].0.id());
        order.dedup_by_key(|i| dirty[*i].0.id());
    }
    let _mirror_guards: Vec<_> = order.into_iter().filter_map(|i| dirty[i].0.mirror_read_guard()).collect();

    let total_runs: usize = laid.copies.iter().map(|c| c.runs.len()).sum();
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(total_runs);
    let mut title_moves: Vec<(usize, usize, usize)> = Vec::new();
    let from_title_bytes = std::sync::atomic::AtomicU64::new(0);
    for ((shadow, _), copy) in dirty.iter().zip(&laid.copies) {
        if copy.runs.is_empty() {
            continue;
        }
        if shadow.mirrorless() {
            let start = shadow.span().0 as usize;
            for &(a, to, n) in &copy.runs {
                title_moves.push((start + a, data(to), n));
                from_title_bytes.fetch_add(n as u64, Ordering::Relaxed);
            }
        } else {
            let from = shadow.card_data() as usize;
            moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, data(to), n)));
        }
    }
    let work: Vec<(usize, &[(usize, usize)], usize, bool, Option<&Shadow>)> = laid
        .work
        .iter()
        .map(|&(which, ranges, to, all_short)| {
            let s = &dirty[which].0;
            let mirrorless = s.mirrorless().then_some(s.as_ref());
            (s.card_data() as usize, ranges, data(to), all_short, mirrorless)
        })
        .collect();
    let wide = crate::shadow::wide_fast();
    let v2 = super::submit_v2_copies();
    let wc_fast = crate::safecopy::wc_stream_fast();
    let cf_fast = super::compare_fetch_fast();
    let use_stream_v2 = wc_fast && !writeback() && crate::safecopy::avx2();
    let use_stream = (fast || mt || cf_fast) && !writeback() && crate::safecopy::avx2_bmi1();
    #[cfg(target_arch = "x86_64")]
    let use_avx2_scatter = v2 && !fast && !mt && crate::safecopy::avx2_bmi1();
    let fast_safe = crate::watch::soft().is_none() && crate::safecopy::on();
    let run_scatter = |i: usize| {
        let (from, ranges, to, all_short, mirrorless) = work[i];
        if let Some(shadow) = mirrorless {
            // SAFETY: inside `shadow` and `memory.data`; `_mirror_guards` held.
            let n = unsafe { scatter_mirrorless(shadow, ranges, all_short, to, use_stream || use_stream_v2) };
            from_title_bytes.fetch_add(n, Ordering::Relaxed);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if wc_fast && crate::safecopy::avx2() {
            // SAFETY: AVX2 checked; inside the CPU-side mapping and `memory.data`.
            unsafe { crate::safecopy::scatter_pairs_wc_avx2(from, ranges, all_short, to) };
            return;
        }
        if fast {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { scatter_buffered(from, ranges, all_short, to, use_stream) };
            if use_stream {
                crate::safecopy::stream_fence();
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_scatter {
            // SAFETY: AVX2 verified above; inside the CPU-side mapping and `memory.data`.
            unsafe { scatter_direct_avx2(from, ranges, all_short, to) };
            return;
        }
        if mt || v2 || wide || cf_fast {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { scatter_direct_fast(from, ranges, all_short, to) };
            return;
        }
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping and inside the memory.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    let copy_run = |from: usize, to: usize, len: usize| -> bool {
        // SAFETY: disjoint non-overlapping destination slices in `memory.data`
        // and read-only CPU-side source mappings.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_stream_v2 {
                return crate::safecopy::copy_to_wc_stream_v2(to as *mut u8, from as *const u8, len);
            }
            #[cfg(target_arch = "x86_64")]
            if use_stream {
                crate::safecopy::copy_to_wc_stream(to as *mut u8, from as *const u8, len);
                return true;
            }
            std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len);
            false
        }
    };
    let min_parallel_bytes = if mt || v2 || cf_fast { PARALLEL_COPY_MIN_BYTES_MT } else { PARALLEL_COPY_MIN_BYTES };
    let copy_task_bytes = if mt || v2 { COPY_TASK_BYTES_MT } else { COPY_TASK_BYTES };
    let has_copies = !moves.is_empty() || !title_moves.is_empty();
    let parallelize_copies = has_copies && (!work.is_empty() || laid.run_bytes >= min_parallel_bytes);
    if parallelize_copies {
        let (copy_pieces, copy_tasks) = pack_copy_tasks_with(&moves, copy_task_bytes);
        let (title_pieces, title_tasks) = pack_copy_tasks_with(&title_moves, copy_task_bytes);
        let n_scatter = work.len();
        let n_copy = copy_tasks.len();
        let total_tasks = n_scatter + n_copy + title_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i);
            } else if i < n_scatter + n_copy {
                let (lo, hi) = copy_tasks[i - n_scatter];
                let mut used_nt = false;
                for &(from, to, len) in &copy_pieces[lo..hi] {
                    used_nt |= copy_run(from, to, len);
                }
                if used_nt {
                    crate::safecopy::stream_fence();
                }
            } else {
                let (lo, hi) = title_tasks[i - n_scatter - n_copy];
                for &(from, to, len) in &title_pieces[lo..hi] {
                    // SAFETY: disjoint slice of mapped send memory; `_mirror_guards` held.
                    unsafe { copy_title_run(from, to, len, use_stream, fast_safe) };
                }
                if use_stream {
                    crate::safecopy::stream_fence();
                }
            }
        };
        if total_tasks > 1 {
            if cf_fast {
                crate::land::each_under_fast(total_tasks, &one);
            } else {
                crate::land::each_under(total_tasks, &one);
            }
        } else if total_tasks == 1 {
            one(0);
        }
    } else {
        if !work.is_empty() {
            if work.len() > 1 {
                if cf_fast {
                    crate::land::each_under_fast(work.len(), &run_scatter);
                } else {
                    crate::land::each_under(work.len(), &run_scatter);
                }
            } else {
                run_scatter(0);
            }
        }
        let mut used_nt = false;
        for &(from, to, len) in &moves {
            used_nt |= copy_run(from, to, len);
        }
        for &(from, to, len) in &title_moves {
            // SAFETY: disjoint slice of mapped send memory; `_mirror_guards` held.
            unsafe { copy_title_run(from, to, len, use_stream || use_stream_v2, fast_safe) };
            used_nt |= use_stream || use_stream_v2;
        }
        if used_nt {
            crate::safecopy::stream_fence();
        }
    }
    let from_title = from_title_bytes.into_inner();
    if from_title != 0 {
        crate::shadow::sent_from_title(from_title);
    }
    STATS[0].fetch_add(laid.run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add((moves.len() + title_moves.len()) as u64, Ordering::Relaxed);
    STATS[2].fetch_add(laid.pair_words, Ordering::Relaxed);
}

fn lay_selected<'a>(slices: &[&'a [(usize, usize)]], chunk: u64, fast: bool, mt: bool) -> Laid<'a> {
    if mt || super::submit_v2_copies() {
        lay_mt(slices, chunk)
    } else if fast
        || crate::shadow::wide_fast()
        || crate::safecopy::wc_stream_fast()
        || super::compare_fetch_fast()
    {
        lay_fast(slices.iter().copied(), chunk)
    } else {
        lay(slices.iter().copied(), chunk)
    }
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let fast = crate::safecopy::fast_copies();
    let mt = crate::safecopy::copies_mt();
    let wide = crate::shadow::wide_fast();
    let v2 = super::submit_v2_copies();
    let wc_fast = crate::safecopy::wc_stream_fast();
    let cf_fast = super::compare_fetch_fast();
    let chunk = chunk_now();
    let laid = if mt || v2 {
        let slices: Vec<&[(usize, usize)]> = dirty.iter().map(|(_, ranges)| ranges.as_slice()).collect();
        lay_mt(&slices, chunk)
    } else if fast || wide || wc_fast || cf_fast {
        lay_fast(dirty.iter().map(|(_, ranges)| ranges.as_slice()), chunk)
    } else {
        lay(dirty.iter().map(|(_, ranges)| ranges.as_slice()), chunk)
    };
    if laid.at == 0 {
        return None;
    }
    // Past `VICTORY_SEND_MOST_MB`: send in disjoint sequential pieces through
    // one reused buffer of at most the largest piece's size.
    if chunk == u64::MAX
        && let Some(budget) = most()
        && laid.at > budget
        && may_cut(host)
    {
        let pieces = cut(dirty.iter().map(|(_, ranges)| ranges.as_slice()), budget);
        if pieces.len() > 1 {
            let size = pieces.iter().map(|p| p.used).max().unwrap_or(laid.at);
            let memory = vec![memory(host, size)?];
            let mut own = Own {
                memory,
                chunk: u64::MAX,
                copies: Vec::new(),
                piece_bytes: vec![0; dirty.len()],
                used: 0,
            };
            let waited = own.in_pieces(host, dirty, &pieces, fast, mt);
            STATS[3].fetch_add(began.elapsed().saturating_sub(waited).as_micros() as u64, Ordering::Relaxed);
            return Some(own);
        }
    }
    let memory: Vec<Memory> = if chunk == u64::MAX {
        vec![memory(host, laid.at)?]
    } else {
        let count = laid.at.div_ceil(chunk);
        (0..count)
            .map(|idx| memory_chunk(host, chunk_need(laid.at, chunk, idx, count), chunk))
            .collect::<Option<_>>()?
    };
    // SAFETY: `memory` holds `laid.at` bytes laid out in `chunk` slices, and
    // each copy's ranges lie inside its CPU-side mapping.
    unsafe {
        fill_laid(
            &laid,
            dirty,
            |at| memory[(at / chunk) as usize].data + (at % chunk) as usize,
            fast,
            mt,
        );
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own {
        memory,
        chunk,
        copies: laid.copies,
        piece_bytes: Vec::new(),
        used: laid.at,
    })
}

impl Own {
    /// Sends a submission cut into `pieces` (more than one) through one reused
    /// buffer: each piece except the last is recorded on [`Ahead`]'s list,
    /// submitted to `host.queue`, and waited for so the buffer can be reused;
    /// the last piece stays in `self` for `card_record`.
    fn in_pieces(
        &mut self,
        host: &Host,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        pieces: &[Piece],
        fast: bool,
        mt: bool,
    ) -> std::time::Duration {
        sender::wait_sent();
        let mut guard = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(ahead)) = guard.as_mut() else {
            fail(format_args!("a submission's sends in pieces with no list to send them"));
        };
        let mut waited = std::time::Duration::ZERO;
        let base = self.memory[0].data;
        for (n, piece) in pieces.iter().enumerate() {
            let slices: Vec<&[(usize, usize)]> = piece.copies().collect();
            let laid = lay_selected(&slices, u64::MAX, fast, mt);
            for (which, copy) in laid.copies.iter().enumerate() {
                let runs: u64 = copy.runs.iter().map(|r| r.2 as u64).sum();
                let pairs: u64 = copy.pairs.iter().map(|p| u64::from(p.1) * 4).sum();
                if let Some(slot) = self.piece_bytes.get_mut(which) {
                    *slot += runs + pairs;
                }
            }
            // SAFETY: `self.memory[0]` was sized for the largest piece and
            // each piece's ranges are a subset of `dirty`.
            unsafe {
                fill_laid(&laid, dirty, |at| base + at as usize, fast, mt);
            }
            self.copies = laid.copies;
            self.used = laid.at;
            if n + 1 == pieces.len() {
                break;
            }
            // SAFETY: our list's previous run completed (each is waited for);
            // `self.memory[0]` holds this piece, and `dirty` buffers are live.
            let sent = unsafe {
                (|| -> windows::core::Result<()> {
                    ahead.allocator.Reset()?;
                    ahead.list.Reset(&ahead.allocator, None)?;
                    self.record_with(host, &ahead.list, dirty, |_| false, None, |_| false);
                    ahead.list.Close()?;
                    host.queue.ExecuteCommandLists(&[Some(ahead.list.cast()?)]);
                    ahead.value += 1;
                    host.queue.Signal(&ahead.fence, ahead.value)?;
                    let waiting = std::time::Instant::now();
                    ahead.fence.SetEventOnCompletion(ahead.value, HANDLE::default())?;
                    waited += waiting.elapsed();
                    Ok(())
                })()
            };
            if let Err(e) = sent {
                fail(format_args!(
                    "a piece of a submission's sends could not go to the card ({e})"
                ));
            }
        }
        PIECES[0].fetch_add(1, Ordering::Relaxed);
        PIECES[1].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        PIECES[2].fetch_add(pieces.iter().map(|p| p.used).sum(), Ordering::Relaxed);
        PIECES[3].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        PIECES[4].fetch_max(self.memory[0].size, Ordering::Relaxed);
        waited
    }

    /// Total bytes sent for dirty entry `which` (long runs + scatter words),
    /// matching `ranges.iter().map(|&(a, b)| (b - a) as u64).sum()` without
    /// rescanning ~108k ranges on the sender thread (exact across all pieces
    /// when sliced by `VICTORY_SEND_MOST_MB`).
    pub(super) fn copy_bytes(&self, which: usize) -> Option<u64> {
        if !self.piece_bytes.is_empty() {
            return self.piece_bytes.get(which).copied();
        }
        let copy = self.copies.get(which)?;
        let runs: u64 = copy.runs.iter().map(|r| r.2 as u64).sum();
        let pairs: u64 = copy.pairs.iter().map(|p| u64::from(p.1) * 4).sum();
        Some(runs + pairs)
    }

    /// Used extent, including the packed scatter pairs, for the copy queue;
    /// `None` when the sends are in more than one chunk.
    pub(super) fn source(&self) -> Option<(&ID3D12Resource, u64)> {
        (self.memory.len() == 1).then(|| (&self.memory[0].buffer, self.used))
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders. `from`: the whole of the sends
    /// elsewhere (when [`Own::source`] gave them).
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // SAFETY: caller upholds `record`'s contract.
        unsafe { self.record_with(host, list, dirty, looked, from, |shadow| shadow.card_has_before()) };
    }

    /// [`Own::record`] with a custom `hashed` predicate (earlier pieces in
    /// [`Own::in_pieces`] pass `|_| false` because no hash pass runs on their
    /// list and buffers decay back to COMMON at the end of execution).
    unsafe fn record_with(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
        hashed: impl Fn(&Shadow) -> bool,
    ) {
        // The buffer laid-out byte `at` lies in, and where in it.
        let source = |at: u64| match from {
            Some(whole) => (whole, at),
            None => (&self.memory[(at / self.chunk) as usize].buffer, at % self.chunk),
        };
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, at, n) in &copy.runs {
                let (buffer, at) = source(at);
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, buffer, at, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if !copy.pairs.is_empty() {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = hashed(shadow);
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || !copy.pairs.is_empty())
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| !c.pairs.is_empty())
            {
                let v2 = super::submit_v2_copies();
                let from_gpu = if v2 { from.map(|whole| whole.GetGPUVirtualAddress()) } else { None };
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                let mut bound = None;
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| !c.pairs.is_empty()) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    for &(at, words) in &copy.pairs {
                        let (gpu, at) = if v2 {
                            match from_gpu {
                                Some(gpu) => (gpu, at),
                                None => (self.memory[(at / self.chunk) as usize].gpu, at % self.chunk),
                            }
                        } else {
                            let (buffer, at) = source(at);
                            (buffer.GetGPUVirtualAddress(), at)
                        };
                        if bound != Some(gpu) {
                            list.SetComputeRootShaderResourceView(1, gpu);
                            bound = Some(gpu);
                        }
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// Pure contiguous `CopyBufferRegion` coalescer (`VICTORY_SENDER_FAST=1`):
    /// merges consecutive copies that target adjacent destination offsets from
    /// adjacent offsets in the same source buffer. Returns the number of
    /// emitted copy regions.
    pub(super) fn coalesce_copy_runs<B: std::marker::Copy + Eq>(
        runs: impl Iterator<Item = (B, u64, u64, u64)>,
        mut emit: impl FnMut(B, u64, u64, u64),
    ) -> usize {
        let mut pending: Option<(B, u64, u64, u64)> = None;
        let mut count = 0usize;
        for (src, dst_off, src_off, len) in runs {
            if len == 0 {
                continue;
            }
            match &mut pending {
                Some((p_src, p_dst, p_src_off, p_len))
                    if *p_src == src && *p_dst + *p_len == dst_off && *p_src_off + *p_len == src_off =>
                {
                    *p_len += len;
                }
                Some((p_src, p_dst, p_src_off, p_len)) => {
                    emit(*p_src, *p_dst, *p_src_off, *p_len);
                    count += 1;
                    *p_src = src;
                    *p_dst = dst_off;
                    *p_src_off = src_off;
                    *p_len = len;
                }
                None => pending = Some((src, dst_off, src_off, len)),
            }
        }
        if let Some((p_src, p_dst, p_src_off, p_len)) = pending {
            emit(p_src, p_dst, p_src_off, p_len);
            count += 1;
        }
        count
    }

    /// Zero-alloc fast [`Own::record`] under `VICTORY_SENDER_FAST=1`:
    /// reuses caller barrier scratch buffers, coalesces adjacent contiguous
    /// `CopyBufferRegion` runs on the same `(dst, src)` pair, uses cached
    /// `Memory.gpu` addresses instead of COM `GetGPUVirtualAddress()` in the
    /// scatter loop, reads caller-snapshotted `has_before` flags, and writes
    /// each dirty shadow's post-record resource state into `end_states`.
    ///
    /// # Safety
    /// Same as [`Own::record`]; `has_before.len() == dirty.len()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_fast(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
        has_before: &[bool],
        first: &mut Vec<D3D12_RESOURCE_BARRIER>,
        last: &mut Vec<D3D12_RESOURCE_BARRIER>,
        end_states: &mut Vec<Option<D3D12_RESOURCE_STATES>>,
    ) {
        // SAFETY: live D3D12 resource when `from` is `Some`.
        let from_gpu = from.map(|b| unsafe { b.GetGPUVirtualAddress() });
        let source_buf = |at: u64| match from {
            Some(whole) => (usize::MAX, whole, at),
            None => {
                let idx = (at / self.chunk) as usize;
                (idx, &self.memory[idx].buffer, at % self.chunk)
            }
        };
        let source_gpu = |at: u64| match from_gpu {
            Some(gpu) => (gpu, at),
            None => {
                let idx = (at / self.chunk) as usize;
                (self.memory[idx].gpu, at % self.chunk)
            }
        };
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        first.clear();
        last.clear();
        end_states.clear();
        end_states.reserve(dirty.len());
        let mut any_pairs = false;
        for (idx, ((shadow, _), copy)) in dirty.iter().zip(&self.copies).enumerate() {
            if !copy.runs.is_empty() {
                Self::coalesce_copy_runs(
                    copy.runs.iter().map(|&(a, at, n)| {
                        let (src_id, _, src_off) = source_buf(at);
                        (src_id, a as u64, src_off, n as u64)
                    }),
                    |src_id, dst_off, src_off, len| {
                        let buffer = match from {
                            Some(whole) if src_id == usize::MAX => whole,
                            _ => &self.memory[src_id].buffer,
                        };
                        // SAFETY: the caller's; live buffers, ranges inside them.
                        unsafe { list.CopyBufferRegion(&shadow.buffer, dst_off, buffer, src_off, len) };
                    },
                );
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if !copy.pairs.is_empty() {
                any_pairs = true;
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = has_before[idx];
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || !copy.pairs.is_empty())
            {
                last.push(transition(&shadow.buffer, was, read));
                state = Some(read);
            }
            end_states.push(state);
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(first);
            }
            if any_pairs
                && let Some(pass) = pass(host)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                let mut bound = None;
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| !c.pairs.is_empty()) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    for &(at, words) in &copy.pairs {
                        let (gpu, at) = source_gpu(at);
                        if bound != Some(gpu) {
                            list.SetComputeRootShaderResourceView(1, gpu);
                            bound = Some(gpu);
                        }
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(last);
            }
        }
    }

    /// The chunks the sends are in.
    #[cfg(test)]
    pub(super) fn chunks(&self) -> usize {
        self.memory.len()
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Sends {
        Sends(self.memory)
    }
}

#[cfg(test)]
pub(super) fn test_short(a: usize, len: usize) -> bool {
    short(a, len)
}

#[cfg(test)]
pub(super) fn test_scatter_baseline(src: &[u8], ranges: &[(usize, usize)], out: &mut [u8]) -> usize {
    let mut dst = out.as_mut_ptr() as *mut [u32; 2];
    let mut written_words = 0usize;
    for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
        for offset in (a..b).step_by(4) {
            // SAFETY: caller provides valid `src` and sufficiently sized `out`.
            unsafe {
                let word = src.as_ptr().add(offset).cast::<u32>().read_unaligned();
                dst.write([offset as u32, word]);
                dst = dst.add(1);
            }
            written_words += 1;
        }
    }
    written_words
}

#[cfg(test)]
pub(super) fn test_scatter_fast(src: &[u8], ranges: &[(usize, usize)], all_short: bool, out: &mut [u8]) {
    // SAFETY: caller provides valid `src` and sufficiently sized `out`.
    unsafe { scatter_direct_fast(src.as_ptr() as usize, ranges, all_short, out.as_mut_ptr() as usize) };
}

#[cfg(test)]
pub(super) fn test_scatter_avx2(src: &[u8], ranges: &[(usize, usize)], all_short: bool, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if crate::safecopy::avx2_bmi1() {
        // SAFETY: AVX2 checked; caller provides valid `src` and sufficiently sized `out`.
        unsafe { scatter_direct_avx2(src.as_ptr() as usize, ranges, all_short, out.as_mut_ptr() as usize) };
        return;
    }
    test_scatter_fast(src, ranges, all_short, out);
}

#[cfg(test)]
pub(super) fn test_lay_compare(
    dirty: &[&[(usize, usize)]],
    chunk: u64,
    workers: usize,
) -> (u64, u64, u64, u64, u64, u64, usize, usize, bool) {
    let a = lay(dirty.iter().copied(), chunk);
    let b = lay_mt_on(dirty, chunk, workers, |n, f| crate::land::test_pool_each(workers, n, f));
    let copies_equal = a.copies.len() == b.copies.len()
        && a.copies
            .iter()
            .zip(&b.copies)
            .all(|(x, y)| x.runs == y.runs && x.pairs == y.pairs);
    (
        a.at,
        b.at,
        a.run_bytes,
        b.run_bytes,
        a.pair_words,
        b.pair_words,
        a.work.len(),
        b.work.len(),
        copies_equal,
    )
}

#[cfg(test)]
mod tests {
    use super::{COPY_TASK_BYTES, pack_copy_tasks};

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        // Verify contiguous reconstruction of the large split move
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    /// Copies' dirty ranges, made up: long runs, short ones (pairs), and
    /// runs of odd lengths, in order and apart.
    fn made_up(copies: usize, seed: u64) -> Vec<Vec<(usize, usize)>> {
        let mut x = seed;
        let mut next = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        (0..copies)
            .map(|_| {
                let mut at = 0usize;
                (0..next(40) + 1)
                    .map(|_| {
                        at += 4 * (next(64) as usize + 1);
                        let len = match next(4) {
                            0 => 4 * (next(64) as usize + 1),
                            1 => next(300_000) as usize + 1,
                            2 => 300_000 + next(200_000) as usize,
                            _ => 260 + next(5000) as usize,
                        };
                        let range = (at, at + len);
                        at += len;
                        range
                    })
                    .collect()
            })
            .collect()
    }

    /// Without chunks the layout is the one sends had before them.
    #[test]
    fn unchunked_sends_are_laid_out_as_before() {
        use super::{lay, short};
        for seed in 0..20 {
            let dirty = made_up(12, seed);
            let laid = lay(dirty.iter().map(Vec::as_slice), u64::MAX);
            let mut at = 0u64;
            for (ranges, copy) in dirty.iter().zip(&laid.copies) {
                let mut runs = Vec::new();
                for &(a, b) in ranges.iter().filter(|r| !short(r.0, r.1 - r.0)) {
                    runs.push((a, at, b - a));
                    at += ((b - a) as u64).next_multiple_of(16);
                }
                let words: usize = ranges.iter().filter(|r| short(r.0, r.1 - r.0)).map(|r| (r.1 - r.0) / 4).sum();
                assert_eq!(copy.runs, runs);
                let pairs = if words > 0 { vec![(at, words as u32)] } else { Vec::new() };
                assert_eq!(copy.pairs, pairs);
                at += (words as u64 * 8).next_multiple_of(16);
            }
            assert_eq!(laid.at, at);
        }
    }

    /// In chunks nothing one copy command or one dispatch reads crosses a
    /// chunk; every byte and word is laid out once, apart from the others.
    #[test]
    fn chunked_sends_lie_inside_their_chunks() {
        use super::{lay, short};
        for (seed, chunk) in (0..20).zip([64u64 << 10, 1 << 20, 8 << 20].into_iter().cycle()) {
            let dirty = made_up(12, seed);
            let laid = lay(dirty.iter().map(Vec::as_slice), chunk);
            let mut spans: Vec<(u64, u64)> = Vec::new();
            for (ranges, copy) in dirty.iter().zip(&laid.copies) {
                let long: Vec<_> = ranges.iter().filter(|r| !short(r.0, r.1 - r.0)).collect();
                // The pieces cover each long range, in order.
                let mut pieces = copy.runs.iter().peekable();
                for &&(a, b) in &long {
                    let mut from = a;
                    while from < b {
                        let &(at_copy, at, n) = pieces.next().expect("a piece");
                        assert_eq!(at_copy, from);
                        assert!(n > 0 && at / chunk == (at + n as u64 - 1) / chunk, "a run across a chunk");
                        assert_eq!(at % 16, 0);
                        spans.push((at, n as u64));
                        from += n;
                    }
                    assert_eq!(from, b);
                }
                assert!(pieces.next().is_none());
                let words: u64 = ranges.iter().filter(|r| short(r.0, r.1 - r.0)).map(|r| (r.1 - r.0) as u64 / 4).sum();
                assert_eq!(copy.pairs.iter().map(|p| u64::from(p.1)).sum::<u64>(), words);
                for &(at, n) in &copy.pairs {
                    assert!(n > 0 && at / chunk == (at + u64::from(n) * 8 - 1) / chunk, "pairs across a chunk");
                    spans.push((at, u64::from(n) * 8));
                }
            }
            // The pieces of work write inside the copy's pairs.
            for &(which, part, at, _) in &laid.work {
                let n = part.iter().filter(|r| short(r.0, r.1 - r.0)).map(|r| (r.1 - r.0) as u64 / 4).sum::<u64>() * 8;
                assert!(laid.copies[which].pairs.iter().any(|&(p, w)| p <= at && at + n <= p + u64::from(w) * 8));
            }
            spans.sort_unstable();
            assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "overlap");
            assert!(spans.last().is_none_or(|l| l.0 + l.1 <= laid.at));
            let bytes: u64 = dirty.iter().flatten().filter(|r| !short(r.0, r.1 - r.0)).map(|r| (r.1 - r.0) as u64).sum();
            assert_eq!(laid.run_bytes, bytes);
        }
    }

    /// A copy with more than RUNS_AT_A_TIME pair ranges whose first piece of
    /// pairs fills a chunk exactly: the next piece starts the next chunk and
    /// is not joined to the first (one dispatch would read past the chunk).
    #[test]
    fn pairs_that_fill_a_chunk_are_not_joined_across_its_edge() {
        use super::{RUNS_AT_A_TIME, lay};
        // One word each: the first piece is RUNS_AT_A_TIME * 8 bytes, the chunk.
        let ranges: Vec<(usize, usize)> = (0..RUNS_AT_A_TIME + 10).map(|i| (8 * i, 8 * i + 4)).collect();
        let chunk = (RUNS_AT_A_TIME * 8) as u64;
        let laid = lay(std::iter::once(ranges.as_slice()), chunk);
        let pairs = &laid.copies[0].pairs;
        assert_eq!(pairs.iter().map(|p| p.1 as usize).sum::<usize>(), ranges.len());
        for &(at, n) in pairs {
            assert!(at / chunk == (at + u64::from(n) * 8 - 1) / chunk, "pairs across a chunk: {pairs:?}");
        }
        assert_eq!(pairs, &[(0, RUNS_AT_A_TIME as u32), (chunk, 10)]);
        // Unchunked: one entry, as before.
        let laid = lay(std::iter::once(ranges.as_slice()), u64::MAX);
        assert_eq!(laid.copies[0].pairs, [(0, ranges.len() as u32)]);
    }

    #[test]
    fn a_chunk_is_a_power_of_two_from_8_to_256_mib() {
        use super::chunk_from;
        assert_eq!(chunk_from(None), 32 << 20);
        assert_eq!(chunk_from(Some(16)), 16 << 20);
        assert_eq!(chunk_from(Some(24)), 32 << 20);
        assert_eq!(chunk_from(Some(1)), 8 << 20);
        assert_eq!(chunk_from(Some(4096)), 256 << 20);
    }

    #[test]
    fn send_spares_keep_todays_line_unless_asked() {
        use super::kept_from;
        assert_eq!(kept_from(false, None), 768 << 20);
        assert_eq!(kept_from(true, None), 256 << 20);
        assert_eq!(kept_from(false, Some(128)), 128 << 20);
        assert_eq!(kept_from(true, Some(64)), 64 << 20);
        assert_eq!(kept_from(false, Some(0)), 0);
        assert_eq!(kept_from(false, Some(u64::MAX)), u64::MAX);
    }

    #[test]
    fn a_trim_keeps_the_hot_floor_and_lets_the_largest_go_first() {
        use super::{TRIM_FLOOR, trim_floor, trim_to};
        assert_eq!(trim_floor(false), TRIM_FLOOR);
        assert_eq!(trim_floor(true), 0);
        const MIB: u64 = 1 << 20;
        // Largest first, as give_back keeps them.
        let mut kept = vec![256 * MIB, 64 * MIB, 16 * MIB, 8 * MIB, 8 * MIB];
        let freed = trim_to(&mut kept, TRIM_FLOOR, |s| *s);
        assert_eq!(freed, vec![256 * MIB, 64 * MIB, 16 * MIB]);
        assert_eq!(kept, vec![8 * MIB, 8 * MIB]);
        // Already at the floor: nothing goes.
        assert!(trim_to(&mut kept, TRIM_FLOOR, |s| *s).is_empty());
        // Commit critical: all of it.
        assert_eq!(trim_to(&mut kept, 0, |s| *s).len(), 2);
        assert!(kept.is_empty());
        assert!(trim_to(&mut kept, 0, |s| *s).is_empty());
    }

    #[test]
    fn fast_copies_lay_and_scatter_match_default() {
        use super::{lay, lay_fast, scatter_buffered, short};
        let mut seed = 0xCAFE_BABEu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let src: Vec<u8> = (0..131_072).map(|i| (i * 29 + 3) as u8).collect();
        for chunk in [u64::MAX, 262_144, 524_288] {
            let mut dirty_vecs: Vec<Vec<(usize, usize)>> = Vec::new();
            for _ in 0..4 {
                let mut v = Vec::new();
                let mut at = 0usize;
                for _ in 0..5000 {
                    let kind = next() % 20;
                    let (a, len) = if kind == 0 {
                        // Long range
                        (at, 260 + (next() % 512))
                    } else if kind == 1 {
                        // Unaligned short range (must NOT go as words!)
                        (at + 1, 8)
                    } else {
                        // Aligned short range (1..=64 words)
                        (at & !3, ((next() % 16) + 1) * 4)
                    };
                    if a + len >= src.len() {
                        break;
                    }
                    v.push((a, a + len));
                    at = a + len + 4;
                }
                dirty_vecs.push(v);
            }
            let laid_off = lay(dirty_vecs.iter().map(Vec::as_slice), chunk);
            let laid_on = lay_fast(dirty_vecs.iter().map(Vec::as_slice), chunk);
            assert_eq!(laid_on.at, laid_off.at);
            assert_eq!(laid_on.run_bytes, laid_off.run_bytes);
            assert_eq!(laid_on.pair_words, laid_off.pair_words);
            assert_eq!(laid_on.copies.len(), laid_off.copies.len());
            for (c_on, c_off) in laid_on.copies.iter().zip(&laid_off.copies) {
                assert_eq!(c_on.runs, c_off.runs);
                assert_eq!(c_on.pairs, c_off.pairs);
            }
            assert_eq!(laid_on.work.len(), laid_off.work.len());
            // Verify scatter_buffered writes bit-identical [u32; 2] pairs as the default path.
            for (w_on, w_off) in laid_on.work.iter().zip(&laid_off.work) {
                assert_eq!((w_on.0, w_on.1, w_on.2), (w_off.0, w_off.1, w_off.2));
                let words: usize = w_off.1.iter().filter(|&&(a, b)| short(a, b - a)).map(|&(a, b)| (b - a) / 4).sum();
                let mut out_off = vec![0u8; words * 8];
                let mut out_on_std = vec![0u8; words * 8];
                let mut out_on_nt = vec![0u8; words * 8];
                let mut to = out_off.as_mut_ptr() as *mut [u32; 2];
                for &(a, b) in w_off.1.iter().filter(|&&(a, b)| short(a, b - a)) {
                    for offset in (a..b).step_by(4) {
                        // SAFETY: inside `src` and `out_off`.
                        unsafe {
                            let word = src.as_ptr().add(offset).cast::<u32>().read_unaligned();
                            to.write([offset as u32, word]);
                            to = to.add(1);
                        }
                    }
                }
                // SAFETY: inside `src` and output buffers.
                unsafe {
                    scatter_buffered(src.as_ptr() as usize, w_on.1, w_on.3, out_on_std.as_mut_ptr() as usize, false);
                    scatter_buffered(src.as_ptr() as usize, w_on.1, w_on.3, out_on_nt.as_mut_ptr() as usize, true);
                    crate::safecopy::stream_fence();
                }
                assert_eq!(out_on_std, out_off);
                assert_eq!(out_on_nt, out_off);
            }
        }
    }

    #[test]
    #[ignore]
    fn cpu_copies_lay_bench() {
        use super::{lay, lay_fast};
        let mut ranges = Vec::with_capacity(108_475);
        let mut at = 0usize;
        for i in 0..108_475usize {
            let len = if i % 109 == 0 { 22_000 } else { ((i % 8) + 1) * 4 };
            ranges.push((at, at + len));
            at += len + 16;
        }
        let mut best_off = f64::MAX;
        let mut best_on = f64::MAX;
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            let a = lay(std::iter::once(ranges.as_slice()), u64::MAX);
            best_off = best_off.min(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&a.at);
            let t0 = std::time::Instant::now();
            let b = lay_fast(std::iter::once(ranges.as_slice()), u64::MAX);
            best_on = best_on.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(a.at, b.at);
        }
        println!("[send::lay 108,475 ranges] OFF {best_off:.3} ms -> ON {best_on:.3} ms ({:.2}x)", best_off / best_on);
    }

    #[test]
    fn copies_mt_lay_and_scatter_match_serial() {
        use super::{COPY_TASK_BYTES_MT, lay, lay_mt_on, pack_copy_tasks_with, scatter_direct_fast, short};
        let _mt = crate::safecopy::TestCopiesMt::on();
        let mut src = vec![0u8; 4 << 20];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
        }
        let mut seed = 0x1357_9BDFu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut dirty_vecs: Vec<Vec<(usize, usize)>> = Vec::new();
        for _ in 0..3 {
            let mut v = Vec::new();
            let mut at = 0usize;
            for _ in 0..9000 {
                let kind = next() % 20;
                let (a, len) = if kind == 0 {
                    (at, 260 + (next() % 512))
                } else if kind == 1 {
                    (at + 1, 8)
                } else {
                    (at & !3, ((next() % 16) + 1) * 4)
                };
                if a + len >= src.len() {
                    break;
                }
                v.push((a, a + len));
                at = a + len + 4;
            }
            dirty_vecs.push(v);
        }
        let slices: Vec<&[(usize, usize)]> = dirty_vecs.iter().map(Vec::as_slice).collect();
        let laid_ref = lay(slices.iter().copied(), u64::MAX);
        // Build reference scatter bytes per copy from serial lay
        let mut ref_pairs = vec![0u8; laid_ref.at as usize];
        for &(which, ranges, at, _) in &laid_ref.work {
            let _ = which;
            let mut to = unsafe { ref_pairs.as_mut_ptr().add(at as usize) } as *mut [u32; 2];
            for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: valid slices.
                    unsafe {
                        let word = src.as_ptr().add(offset).cast::<u32>().read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
        }
        for w in [1usize, 2, 4, 8] {
            let laid_mt = lay_mt_on(&slices, u64::MAX, w, |n, f| crate::land::test_pool_each(w, n, f));
            assert_eq!(laid_mt.at, laid_ref.at, "at mismatch at w={w}");
            assert_eq!(laid_mt.run_bytes, laid_ref.run_bytes, "run_bytes mismatch at w={w}");
            assert_eq!(laid_mt.pair_words, laid_ref.pair_words, "pair_words mismatch at w={w}");
            assert_eq!(laid_mt.copies.len(), laid_ref.copies.len());
            for (c_mt, c_ref) in laid_mt.copies.iter().zip(&laid_ref.copies) {
                assert_eq!(c_mt.runs, c_ref.runs, "runs mismatch at w={w}");
                assert_eq!(c_mt.pairs, c_ref.pairs, "pairs mismatch at w={w}");
            }
            let mut got_pairs = vec![0u8; laid_mt.at as usize];
            let base_dst = got_pairs.as_mut_ptr() as usize;
            let base_src = src.as_ptr() as usize;
            crate::land::test_pool_each(w, laid_mt.work.len(), &|i| {
                let (_, ranges, at, all_short) = laid_mt.work[i];
                // SAFETY: disjoint slices inside `got_pairs` and valid `src`.
                unsafe { scatter_direct_fast(base_src, ranges, all_short, base_dst + at as usize) };
            });
            assert_eq!(got_pairs, ref_pairs, "scatter_direct_fast bytes mismatch at w={w}");
        }
        // Verify pack_copy_tasks_with(COPY_TASK_BYTES_MT) covers every byte of every move.
        let moves = vec![(0usize, 1000usize, 150_000usize), (200_000, 300_000, 5_000), (400_000, 500_000, 128 << 10)];
        let (pieces, tasks) = pack_copy_tasks_with(&moves, COPY_TASK_BYTES_MT);
        assert!(tasks.len() >= 5);
        let total_in: usize = moves.iter().map(|m| m.2).sum();
        let total_out: usize = tasks.iter().flat_map(|&(lo, hi)| &pieces[lo..hi]).map(|p| p.2).sum();
        assert_eq!(total_out, total_in);
    }

    #[test]
    fn ram_tex_deep_send_most_cut_sizing_and_lay_parity() {
        use super::{budget, cut, lay, lay_fast, lay_mt_on, made_for_with, most_from, retain_item_cap};
        const MIB: u64 = 1 << 20;

        // Default OFF & parsing.
        assert_eq!(most_from(None), None);
        assert_eq!(most_from(Some("")), None);
        assert_eq!(most_from(Some("0")), None);
        assert_eq!(most_from(Some("4")), Some(8 * MIB));
        assert_eq!(most_from(Some("128")), Some(128 * MIB));
        assert_eq!(most_from(Some("192")), Some(192 * MIB));
        assert_eq!(most_from(Some("200")), Some(192 * MIB));

        // Unset keeps exact power-of-two; VICTORY_SEND_MOST_MB uses 64 MiB steps above 64 MiB.
        assert_eq!(made_for_with(129 * MIB, false), 256 * MIB);
        assert_eq!(made_for_with(12 * MIB, true), 16 * MIB);
        assert_eq!(made_for_with(48 * MIB, true), 64 * MIB);
        assert_eq!(made_for_with(65 * MIB, true), 128 * MIB);
        assert_eq!(made_for_with(128 * MIB, true), 128 * MIB);
        assert_eq!(made_for_with(129 * MIB, true), 192 * MIB);
        assert_eq!(made_for_with(budget(128 * MIB), true), 128 * MIB);

        // Hot-floor item retention cap never drops steady gameplay buffers <= 128 MiB.
        assert_eq!(retain_item_cap(None), None);
        assert_eq!(retain_item_cap(Some(64 * MIB)), Some(128 * MIB));
        assert_eq!(retain_item_cap(Some(128 * MIB)), Some(128 * MIB));
        assert_eq!(retain_item_cap(Some(192 * MIB)), Some(192 * MIB));

        // Cut a multi-copy mix of short ranges + giant runs under a 2 MiB budget and verify
        // byte-exact coverage, budget bound, and lay/lay_fast/lay_mt parity per piece.
        let cap = 2 * MIB;
        let copy0: Vec<(usize, usize)> = vec![
            (0, 64),
            (128, 256),
            (4096, 4096 + (3 << 20) + 1234),
            (5 << 20, (5 << 20) + 16),
        ];
        let copy1: Vec<(usize, usize)> = vec![
            (0, (1 << 20) + 512),
            (2 << 20, (2 << 20) + (2 << 20)),
        ];
        let dirty_slices: [&[(usize, usize)]; 2] = [&copy0, &copy1];
        let pieces = cut(dirty_slices.iter().copied(), cap);
        assert!(pieces.len() >= 3, "expected >=3 pieces for >6 MiB under 2 MiB cap, got {}", pieces.len());

        let mut covered = [Vec::<(usize, usize)>::new(), Vec::<(usize, usize)>::new()];
        for piece in &pieces {
            assert!(piece.used <= cap, "piece used {} exceeded cap {}", piece.used, cap);
            let slices: Vec<&[(usize, usize)]> = piece.copies().collect();
            let l_def = lay(slices.iter().copied(), u64::MAX);
            let l_fast = lay_fast(slices.iter().copied(), u64::MAX);
            let l_mt = lay_mt_on(&slices, u64::MAX, 4, |n, f| {
                for i in 0..n {
                    f(i);
                }
            });
            assert_eq!(l_def.at, piece.used);
            assert_eq!(l_fast.at, piece.used);
            assert_eq!(l_mt.at, piece.used);
            for c in 0..2 {
                covered[c].extend_from_slice(piece.of(c));
            }
        }
        // Re-coalesce contiguous ranges per copy and verify 100% exact equality with inputs.
        for (c, orig) in dirty_slices.iter().enumerate() {
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for &(a, b) in &covered[c] {
                if let Some(last) = merged.last_mut()
                    && last.1 == a
                {
                    last.1 = b;
                } else {
                    merged.push((a, b));
                }
            }
            assert_eq!(merged.as_slice(), *orig, "copy {c} coverage mismatch across pieces");
        }
    }

    /// Regression + interaction test: `scatter_mirrorless` (with Fix NM-3
    /// `copy_short_safe` fast path) reads directly from title memory without
    /// touching uncommitted `MEM_RESERVE` `self.data`, produces bit-identical
    /// `[offset, word]` pairs to `scatter_buffered` / `scatter_direct_fast`,
    /// and zero-fills unmapped pages cleanly without leaking prior range bytes.
    #[test]
    fn ram_stack_scatter_mirrorless_fast_safe_parity_and_unmapped_zeroing() {
        use super::{scatter_buffered, scatter_direct_fast, scatter_mirrorless, short};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 64 << 10;
        let title: Vec<u8> = (0..LEN).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
        let (shadow, _) = crate::shadow::no_mirror_tests::make_lazy_shadow(title.as_ptr() as u64, LEN as u64);
        assert!(shadow.mirrorless());

        let ranges: Vec<(usize, usize)> = vec![
            (0, 16),
            (64, 128),
            (256, 1024),   // long (> SHORT), must be skipped when all_short=false
            (1536, 1540),
            (2048, 2304),  // exactly SHORT (256 B)
            (4096, 4120),
            (8192, 8448),  // 256 B
            (16384, 16396),
        ];
        let short_words: usize = ranges.iter().filter(|&&(a, b)| short(a, b - a)).map(|&(a, b)| (b - a) / 4).sum();
        let pair_bytes = short_words * 8;
        let mut ref_buf = vec![0u8; pair_bytes];
        let mut ref_direct = vec![0u8; pair_bytes];
        let mut got_no_stream = vec![0u8; pair_bytes];
        let mut got_stream = vec![0u8; pair_bytes];

        unsafe {
            scatter_buffered(title.as_ptr() as usize, &ranges, false, ref_buf.as_mut_ptr() as usize, false);
            scatter_direct_fast(title.as_ptr() as usize, &ranges, false, ref_direct.as_mut_ptr() as usize);
            let _g = shadow.mirror_read_guard();
            let n1 = scatter_mirrorless(&shadow, &ranges, false, got_no_stream.as_mut_ptr() as usize, false);
            let n2 = scatter_mirrorless(&shadow, &ranges, false, got_stream.as_mut_ptr() as usize, true);
            assert_eq!(n1, (short_words * 4) as u64);
            assert_eq!(n2, (short_words * 4) as u64);
        }
        assert_eq!(ref_buf, ref_direct);
        assert_eq!(got_no_stream, ref_buf);
        assert_eq!(got_stream, ref_buf);
        crate::shadow::no_mirror_tests::cleanup_lazy_shadow(shadow);

        // Verify unmapped second page yields zeros (no stale bleed from first page's range).
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        unsafe {
            std::ptr::write_bytes(base, 0xAB, 4096);
            VirtualFree(base.add(4096).cast(), 4096, MEM_DECOMMIT);
        }
        let (sparse_shadow, _) = crate::shadow::no_mirror_tests::make_lazy_shadow(base as u64, 2 * 4096);
        let sparse_ranges = [(0usize, 16usize), (4096usize, 4112usize)];
        let mut sparse_out = vec![0xFFu8; 8 * 8];
        unsafe {
            let _g = sparse_shadow.mirror_read_guard();
            let n = scatter_mirrorless(&sparse_shadow, &sparse_ranges, true, sparse_out.as_mut_ptr() as usize, false);
            assert_eq!(n, 32);
        }
        // First 4 pairs from page 0: word = 0xABABABAB. Next 4 pairs from decommitted page 1: word = 0!
        for k in 0..4 {
            let pair = u64::from_le_bytes(sparse_out[k * 8..(k + 1) * 8].try_into().unwrap());
            assert_eq!(pair as u32, (k * 4) as u32);
            assert_eq!((pair >> 32) as u32, 0xABAB_ABAB);
        }
        for k in 0..4 {
            let pair = u64::from_le_bytes(sparse_out[(4 + k) * 8..(5 + k) * 8].try_into().unwrap());
            assert_eq!(pair as u32, (4096 + k * 4) as u32);
            assert_eq!((pair >> 32) as u32, 0, "unmapped page must zero-fill instead of leaking prior range bytes");
        }
        crate::shadow::no_mirror_tests::cleanup_lazy_shadow(sparse_shadow);
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    /// Critical stack interaction test: `VICTORY_NO_MIRROR=1` (both mirrorless
    /// `MEM_RESERVE` and revived `MEM_COMMIT` lazy shadows) composed with
    /// `VICTORY_SEND_MOST_MB` piece-slicing (`cut` + `lay_selected` + `fill_laid`)
    /// across default, `fast=true`, and `mt=true` paths AND under concurrent
    /// `note_shader_write` / `release_mirror_lazy` contention.
    #[test]
    fn ram_stack_no_mirror_and_send_most_piece_slicing_bit_exact() {
        let _serial = crate::shadow::no_mirror_tests::LAZY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::{cut, fill_laid, lay_selected};
        use crate::shadow::DirtyRanges;

        const LEN0: usize = 3 << 20;
        const LEN1: usize = 2 << 20;
        let title0: Vec<u8> = (0..LEN0).map(|i| ((i.wrapping_mul(37) ^ (i >> 7) ^ 0x5A) & 0xFF) as u8).collect();
        let title1: Vec<u8> = (0..LEN1).map(|i| ((i.wrapping_mul(53) ^ (i >> 5) ^ 0xA5) & 0xFF) as u8).collect();

        // Shadow 0 stays mirrorless (`MEM_RESERVE`); shadow 1 is revived (`MEM_COMMIT`).
        let (s0, _) = crate::shadow::no_mirror_tests::make_lazy_shadow(title0.as_ptr() as u64, LEN0 as u64);
        let (s1, _) = crate::shadow::no_mirror_tests::make_lazy_shadow(title1.as_ptr() as u64, LEN1 as u64);
        s1.note_shader_write();
        assert!(s0.mirrorless());
        assert!(!s1.mirrorless());

        let r0 = vec![
            (0, 64),
            (128, 256),
            (4096, 4096 + (2 << 20) + 1232),
            ((2 << 20) + 16384, (2 << 20) + 16400),
        ];
        let r1 = vec![
            (0, 32),
            (4096, 4096 + (1 << 20) + 512),
            ((1 << 20) + 8192, (1 << 20) + 8256),
        ];
        let dirty = vec![
            (s0.clone(), DirtyRanges::Owned(r0.clone())),
            (s1.clone(), DirtyRanges::Owned(r1.clone())),
        ];

        // Cut under a 1 MiB piece budget -> forces >= 4 pieces splitting giant runs + scatters.
        let cap: u64 = 1 << 20;
        let pieces = cut(dirty.iter().map(|(_, r)| r.as_slice()), cap);
        assert!(pieces.len() >= 4, "expected >=4 pieces, got {}", pieces.len());

        let max_used = pieces.iter().map(|p| p.used).max().unwrap() as usize;
        let mut upload = vec![0u8; max_used];

        for (fast, mt) in [(false, false), (true, false), (false, true)] {
            // Reconstruct the GPU card sides across all sequential pieces into two byte buffers.
            let mut card0 = vec![0u8; LEN0];
            let mut card1 = vec![0u8; LEN1];
            let mut piece_bytes = [0u64; 2];

            for piece in &pieces {
                assert!(piece.used <= cap);
                upload.fill(0xCC);
                let slices: Vec<&[(usize, usize)]> = piece.copies().collect();
                let laid = lay_selected(&slices, u64::MAX, fast, mt);
                assert_eq!(laid.at, piece.used);
                let base = upload.as_mut_ptr() as usize;
                // SAFETY: `upload` has room for `laid.at` bytes; `fill_laid` acquires
                // sorted `_mirror_guards` and handles mirrorless + committed shadows.
                unsafe {
                    fill_laid(&laid, &dirty, |at| base + at as usize, fast, mt);
                }
                for (which, copy) in laid.copies.iter().enumerate() {
                    let dst_card = if which == 0 { &mut card0 } else { &mut card1 };
                    for &(src_off, up_off, n) in &copy.runs {
                        dst_card[src_off..src_off + n]
                            .copy_from_slice(&upload[up_off as usize..up_off as usize + n]);
                        piece_bytes[which] += n as u64;
                    }
                    for &(up_off, words) in &copy.pairs {
                        let start = up_off as usize;
                        for w in 0..words as usize {
                            let pair = u64::from_le_bytes(
                                upload[start + w * 8..start + (w + 1) * 8].try_into().unwrap(),
                            );
                            let off = pair as u32 as usize;
                            let val = (pair >> 32) as u32;
                            dst_card[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                        piece_bytes[which] += u64::from(words) * 4;
                    }
                }
            }

            // Every dirty range in both shadow 0 (mirrorless) and shadow 1 (committed) must be 100% bit-exact.
            let expected0: u64 = r0.iter().map(|&(a, b)| (b - a) as u64).sum();
            let expected1: u64 = r1.iter().map(|&(a, b)| (b - a) as u64).sum();
            assert_eq!(piece_bytes[0], expected0, "fast={fast} mt={mt} shadow 0 byte count");
            assert_eq!(piece_bytes[1], expected1, "fast={fast} mt={mt} shadow 1 byte count");
            for &(a, b) in &r0 {
                assert_eq!(&card0[a..b], &title0[a..b], "fast={fast} mt={mt} mirrorless shadow 0 mismatch at {a}..{b}");
            }
            for &(a, b) in &r1 {
                assert_eq!(&card1[a..b], &title1[a..b], "fast={fast} mt={mt} committed shadow 1 mismatch at {a}..{b}");
            }
        }
        assert!(s0.mirrorless(), "s0 must remain MEM_RESERVE mirrorless after sliced sends");
        crate::shadow::no_mirror_tests::cleanup_lazy_shadow(s0);
        crate::shadow::no_mirror_tests::cleanup_lazy_shadow(s1);
        ram_tex_deep_send_most_cut_sizing_and_lay_parity();
    }

    #[test]
    fn chunked_sends_right_size_and_preserve_warm_singletons() {
        use super::{CHUNK_LEAST, chunk_need, made_for_chunk, spare_fit_in, trim_excess};
        const MIB: u64 = 1 << 20;
        let chunk = 32 * MIB;

        // Single-chunk submissions request exact tail bytes, bucketed 2..=32 MiB.
        assert_eq!(chunk_need(200 << 10, chunk, 0, 1), 200 << 10);
        assert_eq!(made_for_chunk(200 << 10, chunk), CHUNK_LEAST);
        assert_eq!(made_for_chunk(3 * MIB, chunk), 4 * MIB);
        assert_eq!(made_for_chunk(6 * MIB, chunk), 8 * MIB);
        assert_eq!(made_for_chunk(12 * MIB, chunk), 16 * MIB);
        assert_eq!(made_for_chunk(25 * MIB, chunk), 32 * MIB);
        // Multi-chunk submission: full chunk for prefixes, exact tail for last.
        let laid = 70 * MIB;
        let count = laid.div_ceil(chunk);
        assert_eq!(count, 3);
        assert_eq!(chunk_need(laid, chunk, 0, count), 32 * MIB);
        assert_eq!(chunk_need(laid, chunk, 1, count), 32 * MIB);
        assert_eq!(chunk_need(laid, chunk, 2, count), 6 * MIB);
        assert_eq!(made_for_chunk(6 * MIB, chunk), 8 * MIB);

        // Small submission must NOT steal a warm 32 MiB spare when max_reuse caps at 8 MiB.
        let spares = vec![32 * MIB, 16 * MIB, 4 * MIB];
        assert_eq!(spare_fit_in(&spares, 512 << 10, Some(8 * MIB), |&s| s), Some(2));
        let only_large = vec![32 * MIB, 16 * MIB];
        assert_eq!(spare_fit_in(&only_large, 512 << 10, Some(8 * MIB), |&s| s), None);
        assert_eq!(spare_fit_in(&only_large, 12 * MIB, Some(32 * MIB), |&s| s), Some(1));

        // trim_excess evicts >hot_cap first, then largest duplicates, keeping warm singletons.
        let mut pool = vec![64 * MIB, 32 * MIB, 16 * MIB, 8 * MIB, 8 * MIB, 4 * MIB, 4 * MIB, 2 * MIB];
        let evicted = trim_excess(&mut pool, 70 * MIB, 32 * MIB, |&s| s);
        // Total starts 138 MiB; drops 64 (oversized -> 74 MiB), then duplicate 8 (66 MiB <= 70 MiB).
        assert_eq!(evicted, vec![64 * MIB, 8 * MIB]);
        assert_eq!(pool, vec![32 * MIB, 16 * MIB, 8 * MIB, 4 * MIB, 4 * MIB, 2 * MIB]);
    }
}
