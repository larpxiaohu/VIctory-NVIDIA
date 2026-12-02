//! `VICTORY_REFRESH_SPLIT=1`: where the time of a submission's refreshes of
//! copies goes, counted; off by default ([`on`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether a submission's refreshes of copies are split into counters
/// (`VICTORY_REFRESH_SPLIT=1`; off by default: nothing is counted and every
/// place below is one branch). Read once.
///
/// What it counts, beside the frame-rate line, per frame: of every spreading
/// of work over the helpers ([`crate::shadow`]'s pool), the spreading
/// thread's own share and its wait for the last piece, and the helpers' time
/// at work; of every flush of refreshes, its longest item, of what kind and
/// how many bytes; of the refreshes of copies that ask what was written, the
/// time asking and guarding against the time copying, and the bytes by kind
/// of copy and kind of memory; blocks made read-only, the time of those
/// calls and the waits for the guards' lock; the title's write faults and
/// their time; blocks taken again in the same frame; a sample of copied
/// blocks, one in sixteen, compared with what the copy held before; the
/// textures read, by why they were read, those found changed and those read
/// again in the same frame; and the process's page faults.
///
/// Why: in a chase scene the refreshes held 15.2 ms a frame of the
/// submitting thread, and the logs of a release build give their wall time
/// and bytes but nothing of their inside. Written to tell which of the
/// ideas to make them shorter is worth its risk; nothing of it is measured
/// yet. It changes nothing that is copied, guarded or hashed: it writes its
/// own counters, a field of its own beside what a copy or texture keeps, and
/// a thread's own buffer.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_SPLIT").is_some_and(|v| v == "1"))
}

/// The time now, when [`on`].
pub(crate) fn clock() -> Option<std::time::Instant> {
    on().then(std::time::Instant::now)
}

/// Nanoseconds since `at`.
fn ns(at: std::time::Instant) -> u64 {
    at.elapsed().as_nanos() as u64
}

/// Spreadings of work over the helpers; nanoseconds of the spreading
/// thread's own share; nanoseconds of its wait for the last piece.
static FAN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Jobs the helpers did; microseconds of them.
static HELPERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A spreading of work over the helpers ended: `own` nanoseconds of the
/// spreading thread at its own share, `wait` waiting for the last piece.
pub(crate) fn fan_out(own: u64, wait: u64) {
    FAN[0].fetch_add(1, Relaxed);
    FAN[1].fetch_add(own, Relaxed);
    FAN[2].fetch_add(wait, Relaxed);
}

/// A helper did a job of `us` microseconds.
pub(crate) fn helper_worked(us: u64) {
    HELPERS[0].fetch_add(1, Relaxed);
    HELPERS[1].fetch_add(us, Relaxed);
}

/// What an item of a flush was.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A copy's refresh.
    Copy = 0,
    /// A texture's refresh.
    Texture = 1,
}

/// The longest item of the flush going on: [`pack`]ed.
static LONGEST: AtomicU64 = AtomicU64::new(0);

/// The longest item since the last line, [`pack`]ed.
static LARGEST: AtomicU64 = AtomicU64::new(0);

/// Flushes; nanoseconds of their wall; of their longest items; of those, how
/// many were a texture's; bytes of the longest items.
static FLUSH: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

const BYTES_BITS: u32 = 28;
const KIND_BITS: u32 = 2;

/// An item's time, kind and bytes in one word, the time on top: the largest
/// word is the longest item. Nanoseconds are cut at 2^34 (17 seconds),
/// bytes at 2^28 (256 MiB).
fn pack(ns: u64, kind: Kind, bytes: usize) -> u64 {
    let ns = ns.min((1 << (64 - BYTES_BITS - KIND_BITS)) - 1);
    let bytes = (bytes as u64).min((1 << BYTES_BITS) - 1);
    ns << (BYTES_BITS + KIND_BITS) | (kind as u64) << BYTES_BITS | bytes
}

/// [`pack`] undone: nanoseconds, kind, bytes.
fn unpack(word: u64) -> (u64, Kind, u64) {
    let kind = if (word >> BYTES_BITS) & ((1 << KIND_BITS) - 1) == Kind::Texture as u64 { Kind::Texture } else { Kind::Copy };
    (word >> (BYTES_BITS + KIND_BITS), kind, word & ((1 << BYTES_BITS) - 1))
}

/// An item of a flush, begun at `began`, was done: `bytes` of title memory
/// read.
pub(crate) fn item(began: std::time::Instant, kind: Kind, bytes: usize) {
    LONGEST.fetch_max(pack(ns(began), kind, bytes), Relaxed);
}

/// With [`on`]: a copy's refresh, begun at `began`, was done, `bytes` read
/// ([`item`]). Without it: one look at the switch.
pub(crate) fn copy_refreshed(began: std::time::Instant, bytes: usize) {
    if on() {
        item(began, Kind::Copy, bytes);
    }
}

/// A flush of refreshes, counted when this is dropped ([`flush`]).
#[must_use = "the flush is counted when this is dropped"]
pub(crate) struct Flush(Option<std::time::Instant>);

/// A flush of refreshes begun at `began` (the host's own start of it): with
/// [`on`], counted when what this gives is dropped, at the flush's end.
/// Without it: one look at the switch, and nothing is counted.
pub(crate) fn flush(began: std::time::Instant) -> Flush {
    Flush(flush_begin().then_some(began))
}

impl Drop for Flush {
    fn drop(&mut self) {
        if let Some(began) = self.0 {
            flush_end(began);
        }
    }
}

/// A flush of refreshes begins; whether it is counted ([`on`]).
fn flush_begin() -> bool {
    if !on() {
        return false;
    }
    // (Items done outside a flush, one at a time, are not its.)
    LONGEST.store(0, Relaxed);
    true
}

/// The flush begun at `began` ([`flush_begin`]) ended.
fn flush_end(began: std::time::Instant) {
    let wall = ns(began);
    let longest = LONGEST.swap(0, Relaxed);
    let (item, kind, bytes) = unpack(longest);
    FLUSH[0].fetch_add(1, Relaxed);
    FLUSH[1].fetch_add(wall, Relaxed);
    FLUSH[2].fetch_add(item, Relaxed);
    FLUSH[3].fetch_add(u64::from(kind == Kind::Texture), Relaxed);
    FLUSH[4].fetch_add(bytes, Relaxed);
    LARGEST.fetch_max(longest, Relaxed);
}

/// Of title memory a copy's refresh asked about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Memory {
    /// The kernel's write watch tells what was written.
    Watched,
    /// View memory: the guards tell.
    View,
    /// Neither can tell: taken whole.
    Whole,
}

/// Refreshes of copies (parts of a copy's refresh between ranges shaders
/// write: each counted); nanoseconds asking and guarding; nanoseconds
/// copying.
static ITEMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Bytes copied: into copies in the card's memory, plain copies, windows;
/// of memory the kernel watches, view memory, taken whole.
static BYTES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A refresh of a copy (`card`: one in the card's memory; `window`: of
/// title memory outside buffers) asked what was written for `asking`
/// nanoseconds, guarding the blocks again among it, and copied `bytes` of
/// `memory` in `copying` nanoseconds (the walk of its pages among it).
pub(crate) fn copy_item(asking: u64, copying: u64, bytes: usize, card: bool, window: bool, memory: Memory) {
    ITEMS[0].fetch_add(1, Relaxed);
    ITEMS[1].fetch_add(asking, Relaxed);
    ITEMS[2].fetch_add(copying, Relaxed);
    let bytes = bytes as u64;
    BYTES[if card { 0 } else if window { 2 } else { 1 }].fetch_add(bytes, Relaxed);
    BYTES[3 + memory as usize].fetch_add(bytes, Relaxed);
}

/// Calls that made blocks read-only; the blocks; nanoseconds of the calls;
/// waits for the guards' lock (its gate or a stripe of it); nanoseconds of
/// those waits.
static GUARDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A call made `blocks` read-only in the time since `began`.
pub(crate) fn protected(blocks: usize, began: std::time::Instant) {
    GUARDS[0].fetch_add(1, Relaxed);
    GUARDS[1].fetch_add(blocks as u64, Relaxed);
    GUARDS[2].fetch_add(ns(began), Relaxed);
}

/// A thread waited for the guards' lock since `began` (it was taken).
pub(crate) fn guards_waited(began: std::time::Instant) {
    GUARDS[3].fetch_add(1, Relaxed);
    GUARDS[4].fetch_add(ns(began), Relaxed);
}

/// The title's write faults (not our own copies'); nanoseconds of their
/// handling.
static FAULTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A write fault of the title's being handled, timed until dropped.
pub(crate) struct Fault(Option<std::time::Instant>);

impl Fault {
    /// `title`: the write was not one of our own copies'.
    pub(crate) fn begin(title: bool) -> Fault {
        Fault(if title { clock() } else { None })
    }
}

impl Drop for Fault {
    fn drop(&mut self) {
        if let Some(began) = self.0 {
            FAULTS[0].fetch_add(1, Relaxed);
            FAULTS[1].fetch_add(ns(began), Relaxed);
        }
    }
}

/// Whether something stamped `stamp` (0: never; else its frame + 1) and
/// taken again in `frame` was taken in that frame before; and the stamp it
/// has now.
pub(crate) fn stamp(stamp: u64, frame: u64) -> (bool, u64) {
    let now = frame.wrapping_add(1);
    (stamp == now, now)
}

/// [`stamp`] of a block's stamp kept beside a copy's pages.
pub(crate) fn again(at: &AtomicU64, frame: u64) -> bool {
    let (again, now) = stamp(at.load(Relaxed), frame);
    if !again {
        at.store(now, Relaxed);
    }
    again
}

/// Blocks of 64 KiB taken again in the same frame; their bytes in the
/// ranges refreshed.
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `blocks` of a refresh were taken again in the same frame, `bytes` of
/// them in its range.
pub(crate) fn again_taken(blocks: u64, bytes: u64) {
    if blocks > 0 {
        AGAIN[0].fetch_add(blocks, Relaxed);
        AGAIN[1].fetch_add(bytes, Relaxed);
    }
}

/// The block size of the sample compare.
const BLOCK: usize = 64 << 10;
/// The part size of the sample compare.
const PART: usize = 4 << 10;
/// One block in this many is compared.
const SAMPLE_EVERY: u64 = 16;
/// At most this many blocks of one copy are compared (the buffer aside is
/// at most this many blocks).
const SAMPLE_MOST: usize = 16;

/// Blocks compared; of them the same as the copy held whole; 4 KiB parts
/// compared; of them the same; nanoseconds of the compare's own reading
/// (aside before the copy and compared after it, not the copy).
static SAMPLE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

thread_local! {
    /// The copy's bytes of the blocks compared, as they were before the copy.
    static ASIDE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Of title memory `[from, to)`, the whole 64 KiB blocks compared in
/// `frame`: one in sixteen, by address and frame in turn, at most
/// [`SAMPLE_MOST`].
fn sampled(from: usize, to: usize, frame: u64) -> impl Iterator<Item = usize> {
    (from.div_ceil(BLOCK)..to / BLOCK)
        .filter(move |&block| (block as u64).wrapping_add(frame).is_multiple_of(SAMPLE_EVERY))
        .take(SAMPLE_MOST)
}

/// Of two blocks' bytes: whether they are the same, and how many of their
/// 4 KiB parts are.
fn same_parts(was: &[u8], now: &[u8]) -> (bool, usize) {
    let parts = was.chunks(PART).zip(now.chunks(PART)).filter(|(a, b)| a == b).count();
    (parts == was.len().div_ceil(PART), parts)
}

/// A copy's bytes put aside before a copy over them ([`aside`]).
pub(crate) struct Aside {
    copy: *const u8,
    from: usize,
    frame: u64,
    to: usize,
}

/// With [`on`]: before the copy of title memory `[from, to)` into the copy
/// at `copy`, the copy's bytes of the blocks [`sampled`] are read aside, into
/// this thread's buffer. Nothing is written but that buffer.
///
/// # Safety
/// `copy` is readable for `to - from` bytes, and nothing but this thread's
/// copy writes them until [`Aside::compare`].
pub(crate) unsafe fn aside(copy: *const u8, from: usize, to: usize) -> Option<Aside> {
    if !on() {
        return None;
    }
    let frame = crate::frame::current();
    let n = sampled(from, to, frame).count();
    if n == 0 {
        return None;
    }
    let began = std::time::Instant::now();
    ASIDE.with_borrow_mut(|buffer| {
        // (Grown, never cut: a longer sample after a shorter one is not
        // filled with zeros first.)
        if buffer.len() < n * BLOCK {
            buffer.resize(n * BLOCK, 0);
        }
        for (i, block) in sampled(from, to, frame).enumerate() {
            // SAFETY: the block lies in `[from, to)` (the caller's).
            let was = unsafe { std::slice::from_raw_parts(copy.add(block * BLOCK - from), BLOCK) };
            buffer[i * BLOCK..(i + 1) * BLOCK].copy_from_slice(was);
        }
    });
    SAMPLE[4].fetch_add(ns(began), Relaxed);
    Some(Aside { copy, from, frame, to })
}

impl Aside {
    /// After the copy: the blocks put aside compared with what the copy
    /// holds now. Only read.
    ///
    /// # Safety
    /// As for [`aside`]; the copy is done.
    pub(crate) unsafe fn compare(self) {
        let began = std::time::Instant::now();
        let (mut blocks, mut same, mut parts, mut same_parts_n) = (0u64, 0u64, 0u64, 0u64);
        ASIDE.with_borrow(|buffer| {
            for (i, block) in sampled(self.from, self.to, self.frame).enumerate() {
                // SAFETY: as in `aside`.
                let now = unsafe { std::slice::from_raw_parts(self.copy.add(block * BLOCK - self.from), BLOCK) };
                let (whole, n) = same_parts(&buffer[i * BLOCK..(i + 1) * BLOCK], now);
                blocks += 1;
                same += u64::from(whole);
                parts += (BLOCK / PART) as u64;
                same_parts_n += n as u64;
            }
        });
        for (i, n) in [blocks, same, parts, same_parts_n, ns(began)].into_iter().enumerate() {
            SAMPLE[i].fetch_add(n, Relaxed);
        }
    }
}

/// Why a texture's memory was read at a check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// The kernel's write watch saw a write: read and detiled, not hashed.
    Watched = 0,
    /// Asked to be exact.
    Exact = 1,
    /// The guards saw a write.
    Written = 2,
    /// Its turn of every eighth frame.
    Turn = 3,
    /// Only because it is hot (new, or found changed unseen of late).
    Hot = 4,
    /// Nothing tells of writes to it (not guarded, or alone): hashed at
    /// every check.
    Unguarded = 5,
}

const WHY: [&str; 6] = ["the write watch saw a write", "asked exact", "the guards saw a write", "its turn", "hot only", "unguarded"];

/// Every how many frames a guarded texture unwritten is hashed in turn
/// (`crate::texture`'s, the same).
const HASH_EVERY: u64 = 8;

/// Why a guarded texture at `address` is read at a check in `frame`
/// (`written`: the guards saw a write since its last; `hot_until`: the
/// frame it is hot until, its first check's frame + 64 or later; `hot_on`:
/// textures are made hot at all); `None`: it is not read. Written ahead of
/// its turn, its turn ahead of hot: what is counted as hot is read only
/// because it is.
pub(crate) fn hash_reason(exact: bool, written: bool, frame: u64, address: usize, hot_until: u64, hot_on: bool) -> Option<Why> {
    let turn = frame.wrapping_add((address >> 16) as u64).is_multiple_of(HASH_EVERY);
    let hot = hot_on && frame < hot_until;
    if exact {
        Some(Why::Exact)
    } else if written {
        Some(Why::Written)
    } else if turn {
        Some(Why::Turn)
    } else if hot {
        Some(Why::Hot)
    } else {
        None
    }
}

/// Bytes of textures read, by [`Why`]; of them found changed by their
/// hash; bytes hashed again in the same frame.
static TEXTURES: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
static TEXTURES_AGAIN: AtomicU64 = AtomicU64::new(0);

/// A texture's check read `read` bytes, for `why`; `changed`: its hash
/// changed; `hashed_in`: the [`stamp`] of the frame it was hashed in.
pub(crate) fn texture(why: Why, read: usize, changed: bool, hashed_in: &mut u64) {
    if read == 0 {
        return;
    }
    let read = read as u64;
    TEXTURES[0][why as usize].fetch_add(read, Relaxed);
    if why == Why::Watched {
        return;
    }
    if changed {
        TEXTURES[1][why as usize].fetch_add(read, Relaxed);
    }
    let again;
    (again, *hashed_in) = stamp(*hashed_in, crate::frame::current());
    if again {
        TEXTURES_AGAIN.fetch_add(read, Relaxed);
    }
}

/// Bytes of textures not hashed again in a frame they were hashed whole in
/// (`VICTORY_HASH_ONCE`, `crate::texture`).
static TEXTURES_PASSED: AtomicU64 = AtomicU64::new(0);

/// With [`on`]: a texture's check passed over its `bytes`, hashed whole in
/// this frame already (`VICTORY_HASH_ONCE`).
pub(crate) fn texture_passed(bytes: usize) {
    TEXTURES_PASSED.fetch_add(bytes as u64, Relaxed);
}

/// The process's page faults at the last line.
static PAGE_FAULTS: AtomicU64 = AtomicU64::new(0);

fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

/// The lines beside the frame-rate line, per frame, with [`on`].
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
    let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / frames;
    let mb = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / frames;
    let (flushes, wall, longest, textures, longest_mb) =
        (take(&FLUSH[0]), ms(&FLUSH[1]), ms(&FLUSH[2]), take(&FLUSH[3]), mb(&FLUSH[4]));
    let (largest_ns, largest_kind, largest_bytes) = unpack(LARGEST.swap(0, Relaxed));
    let (fans, own, wait) = (take(&FAN[0]), ms(&FAN[1]), ms(&FAN[2]));
    let (jobs, working) = (take(&HELPERS[0]), HELPERS[1].swap(0, Relaxed) as f64 / 1e3 / frames);
    tracing::info!(
        "refreshes split per frame (VICTORY_REFRESH_SPLIT=1): {flushes:.0} flushes, {wall:.2} ms of wall, their longest items \
         {longest:.2} ms ({:.0} % of it; {textures:.0} of them a texture's refresh, {longest_mb:.1} MB read in them), the longest \
         of all {} of {:.1} MB in {:.2} ms; work spread over threads {fans:.0} times, the spreading thread {own:.2} ms at its own \
         share and {wait:.2} ms waiting for the last piece; the helpers {jobs:.0} jobs, {working:.2} ms at work",
        if wall > 0.0 { longest / wall * 100.0 } else { 0.0 },
        if largest_kind == Kind::Texture { "a texture's refresh" } else { "a copy's refresh" },
        largest_bytes as f64 / 1e6,
        largest_ns as f64 / 1e6,
    );
    let (items, asking, copying) = (take(&ITEMS[0]), ms(&ITEMS[1]), ms(&ITEMS[2]));
    let bytes: [f64; 6] = std::array::from_fn(|i| mb(&BYTES[i]));
    let (again, again_mb) = (take(&AGAIN[0]), mb(&AGAIN[1]));
    let sample: [f64; 4] = std::array::from_fn(|i| take(&SAMPLE[i]));
    let sampling = ms(&SAMPLE[4]);
    let (calls, blocks, protecting, waits, waiting) =
        (take(&GUARDS[0]), take(&GUARDS[1]), ms(&GUARDS[2]), take(&GUARDS[3]), ms(&GUARDS[4]));
    let (faults, faulting) = (take(&FAULTS[0]), ms(&FAULTS[1]));
    let now = page_faults();
    let was = PAGE_FAULTS.swap(now, Relaxed);
    let page_faults = if was == 0 { 0.0 } else { now.saturating_sub(was) as f64 / frames };
    tracing::info!(
        "refreshes of copies split per frame (VICTORY_REFRESH_SPLIT=1): {items:.0} that asked, {asking:.2} ms asking and \
         guarding, {copying:.2} ms copying (with the sample compare's own reading, {sampling:.2} ms), all threads; MB copied into \
         copies in the card's memory {:.1}, plain copies {:.1}, \
         windows {:.1}; of memory the kernel watches {:.1}, view memory {:.1}, taken whole {:.1}; blocks of 64 KiB taken again in \
         the same frame {again:.0}, {again_mb:.1} MB of range; sampled blocks {:.0}, {:.0} the same as the copy held before, \
         {:.0} of {:.0} 4 KiB parts the same; {blocks:.0} blocks made read-only in {calls:.0} calls, {protecting:.2} ms; \
         {waiting:.2} ms waiting for the guards' lock ({waits:.0} waits); the title's write faults {faults:.0}, {faulting:.2} ms; \
         page faults of the process {page_faults:.0}",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], sample[0], sample[1], sample[3], sample[2],
    );
    let read: [f64; 6] = std::array::from_fn(|i| mb(&TEXTURES[0][i]));
    let changed: [f64; 6] = std::array::from_fn(|i| mb(&TEXTURES[1][i]));
    let again = mb(&TEXTURES_AGAIN);
    let passed = mb(&TEXTURES_PASSED);
    if read.iter().sum::<f64>() + passed > 0.0 {
        let by: Vec<String> = (1..6).map(|i| format!("{} {:.1} ({:.1} changed)", WHY[i], read[i], changed[i])).collect();
        tracing::info!(
            "texture checks per frame (VICTORY_REFRESH_SPLIT=1): MB read whole and detiled as {} {:.1}; MB hashed by why: {}; \
             MB hashed again in the same frame {again:.1}; MB not hashed again, hashed whole in the frame already \
             (VICTORY_HASH_ONCE) {passed:.1}",
            WHY[0],
            read[0],
            by.join(", "),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, Why, hash_reason, pack, same_parts, sampled, stamp, unpack};

    /// Why a texture is read, against a table: (exact, written, frame,
    /// address, hot until, hot on) and the answer.
    #[test]
    fn hash_reason_table() {
        // Address 0: its turn in frames 0, 8, 16; address 0x10000 in 7, 15.
        let table: &[(bool, bool, u64, usize, u64, bool, Option<Why>)] = &[
            (true, false, 3, 0, 0, true, Some(Why::Exact)),
            (true, true, 8, 0, 100, true, Some(Why::Exact)),
            (false, true, 3, 0, 0, true, Some(Why::Written)),
            (false, true, 8, 0, 100, true, Some(Why::Written)),
            (false, false, 8, 0, 0, true, Some(Why::Turn)),
            (false, false, 16, 0, 100, true, Some(Why::Turn)),
            (false, false, 7, 0x10000, 0, true, Some(Why::Turn)),
            (false, false, 8, 0x10000, 0, true, None),
            // First seen in frame 10: hot until 74.
            (false, false, 10, 0, 74, true, Some(Why::Hot)),
            (false, false, 73, 0, 74, true, Some(Why::Hot)),
            (false, false, 74, 0, 74, true, None),
            (false, false, 75, 0, 74, true, None),
            (false, false, 10, 0, 74, false, None),
            (false, false, 3, 0, 0, true, None),
        ];
        for &(exact, written, frame, address, hot_until, hot_on, want) in table {
            assert_eq!(
                hash_reason(exact, written, frame, address, hot_until, hot_on),
                want,
                "exact {exact} written {written} frame {frame} address {address:#x} hot until {hot_until} hot {hot_on}"
            );
        }
    }

    /// The frame stamp over a sequence of takes: again only for a second
    /// take in the same frame.
    #[test]
    fn stamp_again_in_the_same_frame() {
        let takes: &[(u64, bool)] = &[(0, false), (0, true), (0, true), (1, false), (3, false), (3, true), (4, false), (0, false)];
        let mut at = 0;
        for (i, &(frame, want)) in takes.iter().enumerate() {
            let again;
            (again, at) = stamp(at, frame);
            assert_eq!(again, want, "take {i} in frame {frame}");
        }
        // The kept stamp the same way.
        let kept = std::sync::atomic::AtomicU64::new(0);
        let seen: Vec<bool> = takes.iter().map(|&(frame, _)| super::again(&kept, frame)).collect();
        assert_eq!(seen, takes.iter().map(|t| t.1).collect::<Vec<_>>());
    }

    #[test]
    fn longest_item_packed() {
        assert_eq!(unpack(pack(1_234_567, Kind::Texture, 4096)), (1_234_567, Kind::Texture, 4096));
        assert_eq!(unpack(pack(7, Kind::Copy, 0)), (7, Kind::Copy, 0));
        // The longer is the larger word, whatever the bytes.
        assert!(pack(2, Kind::Copy, 0) > pack(1, Kind::Texture, (1 << 28) - 1));
        // Cut, not wrapped.
        assert_eq!(unpack(pack(u64::MAX, Kind::Copy, usize::MAX)), ((1 << 34) - 1, Kind::Copy, (1 << 28) - 1));
    }

    #[test]
    fn sample_one_block_in_sixteen() {
        const B: usize = 64 << 10;
        // 64 whole blocks: 4 of them, at most 16.
        assert_eq!(sampled(0, 64 * B, 0).collect::<Vec<_>>(), vec![0, 16, 32, 48]);
        assert_eq!(sampled(0, 64 * B, 1).collect::<Vec<_>>(), vec![15, 31, 47, 63]);
        assert_eq!(sampled(0, 1024 * B, 0).count(), 16);
        // Blocks in part are not compared.
        assert!(sampled(1, 16 * B + 1, 0).next().is_none());
        assert_eq!(sampled(0, 16 * B + 1, 0).collect::<Vec<_>>(), vec![0]);
        let mut was = vec![0u8; B];
        let now = was.clone();
        assert_eq!(same_parts(&was, &now), (true, 16));
        was[5000] = 1;
        assert_eq!(same_parts(&was, &now), (false, 15));
    }
}
