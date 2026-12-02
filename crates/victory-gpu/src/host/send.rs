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
    let floor = trim_floor(crate::residency::critical_commit());
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_to(&mut spare, floor, |m| m.size)
    };
    drop(freed);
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

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None if writeback() => host.writeback_upload_buffer(size).or_else(|| host.upload_buffer(size))?,
        None => host.upload_buffer(size)?,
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

/// The submission has run.
pub(super) fn give_back(sends: Sends) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.extend(sends.0);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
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
/// pairs (which copy, its ranges, where their pairs go); bytes laid out,
/// bytes of runs, words of pairs.
struct Laid<'a> {
    copies: Vec<Copy>,
    work: Vec<(usize, &'a [(usize, usize)], u64)>,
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
            work.push((which, part, at));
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

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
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

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let chunk = chunk_now();
    let Laid {
        copies,
        work,
        at,
        run_bytes: total_run_bytes,
        pair_words: total_pair_words,
    } = lay(dirty.iter().map(|(_, ranges)| ranges.as_slice()), chunk);
    if at == 0 {
        return None;
    }
    let memory: Vec<Memory> = if chunk == u64::MAX {
        vec![memory(host, at)?]
    } else {
        (0..at.div_ceil(chunk)).map(|_| memory(host, chunk)).collect::<Option<_>>()?
    };
    // Where laid-out byte `at` is mapped.
    let data = |at: u64| memory[(at / chunk) as usize].data + (at % chunk) as usize;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, data(to), n)));
    }
    let work: Vec<(usize, &[(usize, usize)], usize)> =
        work.into_iter().map(|(which, ranges, to)| (dirty[which].0.card_data() as usize, ranges, data(to))).collect();
    let run_scatter = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    let parallelize_copies = !moves.is_empty() && (!work.is_empty() || total_run_bytes >= PARALLEL_COPY_MIN_BYTES);
    if parallelize_copies {
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        let n_scatter = work.len();
        let total_tasks = n_scatter + copy_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i);
            } else {
                let (lo, hi) = copy_tasks[i - n_scatter];
                for &(from, to, len) in &copy_pieces[lo..hi] {
                    // SAFETY: disjoint non-overlapping destination slices in
                    // `memory.data` and read-only CPU-side source mappings.
                    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
                }
            }
        };
        if total_tasks > 1 {
            crate::land::each_under(total_tasks, &one);
        } else if total_tasks == 1 {
            one(0);
        }
    } else {
        if !work.is_empty() {
            if work.len() > 1 {
                crate::land::each_under(work.len(), &run_scatter);
            } else {
                run_scatter(0);
            }
        }
        for &(from, to, len) in &moves {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
        }
    }
    STATS[0].fetch_add(total_run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(total_pair_words, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, chunk, copies, used: at })
}

impl Own {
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
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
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
            let hashed = shadow.card_has_before();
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
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                let mut bound = None;
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| !c.pairs.is_empty()) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    for &(at, words) in &copy.pairs {
                        let (buffer, at) = source(at);
                        let gpu = buffer.GetGPUVirtualAddress();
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
            for &(which, part, at) in &laid.work {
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
}
