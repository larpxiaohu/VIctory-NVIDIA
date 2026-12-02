//! Write marks: what the host shares between its parts for them (types,
//! layouts, counters), and the stubs each part fills.
//!
//! Shaders translated with marks (`victory_shader::emit::WRITE_MARKS_SWITCH`)
//! store a 1 for every 64 KiB piece of a host copy they change, into the
//! MARKS buffer (`victory_shader::emit::SLOT_WRITTEN`). The compare after a
//! submission (`crate::host`'s `CARD_COMPARE`) may then skip a piece whose
//! mark is 0, when every range declared over it is marked
//! ([`crate::host::DeclRange::marked`]) and the piece is not unsure
//! ([`crate::shadow::Unsure`]). Until the parts are filled in, nothing is
//! marked and every piece is compared in full, as before marks.
//!
//! Owners (one function, one owner):
//! - translator, `crates\victory-shader` (author A): what the shaders store,
//!   `MarkReport`.
//! - host words, entries, declarations (author B): [`mark_entry`],
//!   [`marks_gpu`], [`RootBound`], `Shadow::mark_base`, the `ListView`
//!   entries, `HostPipeline::marks_complete`, the shader cache's `MarkReport`
//!   and keys, [`INCOMPLETE_PIPELINES`], [`ROOT_LIMIT_FALLBACKS`].
//! - the compare (author C): [`CompareRun`], [`FetchRange`], [`slot_of`],
//!   [`honour`], `Shadow::unsure`, `crate::host::bind_compare` and
//!   `card_pass`, the [`MISSED`] buffer's writing, [`UNSURE_ADDED`],
//!   [`UNSURE_COMPARED`].
//! - CHECK (author D): [`check`], the 1-s line and the ring's reader.
#![allow(dead_code)] // the parts that use them come with each author

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

pub(crate) mod check;

/// A compare run's kind ([`CompareRun::kind`], the compare's constant): every
/// piece hashed and compared, as before marks.
pub(crate) const KIND_FULL: u32 = 0;
/// A compare run's kind: a piece whose mark is 0 is not hashed; its flag is
/// 0 with the stored hash folded above it. Never with mode 0.
pub(crate) const KIND_HONOURED: u32 = 1;

/// The compare's counters for CHECK and the gain, in the `missed` buffer
/// (dwords, PC memory the card writes; read when the submission's compare is
/// back). [`MISSED_HONOURED`]: would have been honoured, mark 0, but the piece
/// differs: a lost write if honoured (must stay 0).
pub(crate) const MISSED_HONOURED: usize = 0;
/// Would have been honoured, mark 0, and the piece is the same: the gain.
pub(crate) const MISSED_SKIPPABLE: usize = 1;
/// Marked (mark 1), and the piece is the same.
pub(crate) const MISSED_MARKED_EQUAL: usize = 2;
/// Marked, and the piece differs.
pub(crate) const MISSED_MARKED_CHANGED: usize = 3;
/// Mode 1 with the flag set: the mark set again (left 1).
pub(crate) const MISSED_MODE1_SET: usize = 4;
/// A FULL piece that differs.
pub(crate) const MISSED_FULL_CHANGED: usize = 5;
/// The counters above.
pub(crate) const MISSED_COUNTERS: usize = 6;
/// The dword after the counters: how many entries were put in the ring
/// (it wraps at [`MISSED_RING`]).
pub(crate) const MISSED_RING_AT: usize = MISSED_COUNTERS;
/// Entries of the ring of pieces with a cause, after [`MISSED_RING_AT`].
pub(crate) const MISSED_RING: usize = 255;
/// Dwords of a ring entry: the copy (its `Shadow::id`, low 32 bits), the
/// piece, the cause (`CAUSE_*`).
pub(crate) const MISSED_ENTRY_DWORDS: usize = 3;
/// Dwords of the `missed` buffer.
pub(crate) const MISSED: usize = MISSED_RING_AT + 1 + MISSED_RING * MISSED_ENTRY_DWORDS;
/// Ring cause: would have been honoured, mark 0, the piece differs.
pub(crate) const CAUSE_HONOURED_MISSED: u32 = 1;
/// Ring cause: compared in full because it was unsure.
pub(crate) const CAUSE_UNSURE: u32 = 2;

/// Host counters since the start (read by the 1-s line): pieces made unsure
/// (declared, neither compared nor hashed anew).
pub(crate) static UNSURE_ADDED: AtomicU64 = AtomicU64::new(0);
/// Unsure pieces compared (and so no longer unsure).
pub(crate) static UNSURE_COMPARED: AtomicU64 = AtomicU64::new(0);
/// Pipelines made whose marks are not complete (a stage's `MarkReport`).
pub(crate) static INCOMPLETE_PIPELINES: AtomicU64 = AtomicU64::new(0);
/// Pipelines translated without marks for the root signature's limit.
pub(crate) static ROOT_LIMIT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Draws of shaders with marks dropped because the MARKS buffer or the
/// sink's table could not be made (said once when it is not made).
pub(crate) static MARKS_DROPPED: AtomicU64 = AtomicU64::new(0);

/// The view a root UAV parameter binds in a draw or dispatch, found once
/// before the user-data words are computed and used by both
/// (`USER_VIEW_MARK`'s words and the binding and its declaration), so that
/// both name the same copy.
#[derive(Clone)]
pub(crate) struct RootBound {
    /// The copy bound (none: the sink).
    pub(crate) shadow: Option<Arc<Shadow>>,
    /// GPU address of the bound view's byte 0 (16-aligned, before the
    /// view's bias).
    pub(crate) view_gpu: u64,
    /// The list's view slot it is bound from, if it is bound from one.
    pub(crate) slot: Option<u32>,
}

/// The mark entry of a view of `copy` whose byte 0 is at GPU address
/// `view_gpu`, of elements of `unit` bytes
/// (`victory_shader::emit::mark_entry_words`): its byte `b` marks the MARKS
/// dword of the compare's piece that holds it (`Shadow::card_piece_of`). The
/// sink for no copy, a copy without marks (`Shadow::mark_base`), a view that
/// does not begin in the copy, or elements of no known bytes (0) or too wide
/// for the entry (typed marks are counted in the view's elements).
pub(crate) fn mark_entry(copy: Option<&Shadow>, view_gpu: u64, unit: u32) -> [u32; 2] {
    use victory_shader::emit::{MARK_PIECE_BYTES, MARK_SINK_ENTRY, mark_entry_words};
    let Some(copy) = copy else { return MARK_SINK_ENTRY };
    let Some(base) = copy.mark_base() else { return MARK_SINK_ENTRY };
    let (start, len) = copy.span();
    let Some(offset) = view_gpu.checked_sub(copy.buffer_gpu()).filter(|&at| at <= len) else {
        return MARK_SINK_ENTRY;
    };
    if unit == 0 || unit > victory_shader::emit::MARK_OFFSET_BITS {
        return MARK_SINK_ENTRY;
    }
    mark_entry_words(base, start % u64::from(MARK_PIECE_BYTES) + offset, unit)
}

/// Byte 0 of the view a root UAV binds for the address at GPU address
/// `address_gpu` of a buffer at `buffer_gpu`: 16 bytes or fewer below it,
/// where raw views begin (the shader adds the rest, `USER_VIEW_BIAS`).
pub(crate) fn root_view_gpu(buffer_gpu: u64, address_gpu: u64) -> u64 {
    buffer_gpu + ((address_gpu - buffer_gpu) & !15)
}

/// The MARKS buffer of the shaders with marks and of the compare: made at
/// the first ask, for the process (never regrown or bound anew).
struct Marks {
    _buffer: ID3D12Resource,
    gpu: u64,
}

// SAFETY: the buffer is only kept alive; D3D12 objects are free-threaded.
unsafe impl Send for Marks {}
// SAFETY: as above.
unsafe impl Sync for Marks {}

fn marks() -> Option<&'static Marks> {
    marks_of(crate::host::host()?)
}

/// The MARKS buffer made with `host` (the one of the process; the compare
/// binds it too, made with the host while it makes the compare).
fn marks_of(host: &crate::host::Host) -> Option<&'static Marks> {
    static MARKS: std::sync::OnceLock<Option<Marks>> = std::sync::OnceLock::new();
    MARKS
        .get_or_init(|| {
            let bytes = u64::from(victory_shader::emit::MARK_BUFFER_DWORDS) * 4;
            let Some(buffer) = host.uav_buffer(bytes) else {
                tracing::warn!("write marks: no MARKS buffer; draws of shaders with marks are dropped");
                return None;
            };
            crate::host::name(&buffer, || "write marks by piece of the copies".to_owned());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Marks { _buffer: buffer, gpu })
        })
        .as_ref()
}

/// GPU address of the MARKS buffer (`victory_shader::emit::MARK_BUFFER_DWORDS`
/// dwords, in unordered access for the process), bound wherever a shader
/// with marks or the compare runs; 0 if it could not be made (then nothing
/// is marked: [`marks_live`]).
pub(crate) fn marks_gpu() -> u64 {
    marks().map_or(0, |m| m.gpu)
}

/// As [`marks_gpu`], made with `host` (for the compare, made while the host
/// is: no ask for the host itself).
pub(crate) fn marks_gpu_of(host: &crate::host::Host) -> u64 {
    marks_of(host).map_or(0, |m| m.gpu)
}

/// Whether shaders are translated with marks (`VICTORY_WRITE_MARKS=1`) and
/// the MARKS buffer is there: only then do copies get marks
/// (`Shadow::mark_base`) and declarations say `marked`.
pub(crate) fn marks_live() -> bool {
    victory_shader::emit::write_marks_on() && marks_gpu() != 0
}

/// A mark table of one entry, the sink's, for shaders with marks drawn
/// without a view heap of their own table (its last index is 0); 0 if it
/// could not be made.
pub(crate) fn sink_views_gpu() -> u64 {
    struct Sink(#[allow(dead_code)] ID3D12Resource, u64);
    // SAFETY: as for [`Marks`].
    unsafe impl Send for Sink {}
    // SAFETY: as above.
    unsafe impl Sync for Sink {}
    static SINK: std::sync::OnceLock<Option<Sink>> = std::sync::OnceLock::new();
    SINK.get_or_init(|| {
        let entry = victory_shader::emit::MARK_SINK_ENTRY;
        let Some((buffer, data)) = crate::host::host()?.upload_buffer_own(16) else {
            tracing::warn!("write marks: no table of the sink's entry; draws of shaders with marks and no heap table are dropped");
            return None;
        };
        crate::host::name(&buffer, || "write marks: the sink's entry".to_owned());
        // SAFETY: the buffer's mapping, 16 bytes; a live buffer.
        let gpu = unsafe {
            let words = data.cast::<u32>();
            for (i, w) in [entry[0], entry[1], entry[0], entry[1]].into_iter().enumerate() {
                words.add(i).write_volatile(w);
            }
            buffer.GetGPUVirtualAddress()
        };
        Some(Sink(buffer, gpu))
    })
    .as_ref()
    .map_or(0, |s| s.1)
}

/// The mark entries of a view heap's slots (`MARK_VIEWS`, the shaders'
/// `t<SLOT_MARK_VIEWS>`): two dwords per slot, `size + 1` entries for a heap
/// of `size` descriptors, the last the sink's (shaders clamp the slot to it,
/// `USER_MARK_VIEWS_LAST`), all the sink's at first. In the PC's memory
/// beside the descriptors, written where they are (`HostHeap::copy_to`).
pub(crate) struct MarkViews {
    buffer: ID3D12Resource,
    gpu: u64,
    data: *mut u32,
    size: u32,
}

// SAFETY: the mapping is the table's own and lives as long as it; each
// entry is written by the one thread that writes its slot's descriptor.
unsafe impl Send for MarkViews {}
// SAFETY: as above.
unsafe impl Sync for MarkViews {}

impl MarkViews {
    /// The table of a view heap of `size` descriptors; `None` if no upload
    /// buffer could be had.
    pub(crate) fn new(size: u32) -> Option<MarkViews> {
        let host = crate::host::host()?;
        let entries = u64::from(size) + 1;
        let bytes = entries * u64::from(victory_shader::emit::MARK_VIEW_DWORDS) * 4;
        let (buffer, data) = host.upload_buffer_own(bytes)?;
        crate::host::name(&buffer, || "write marks by view heap slot".to_owned());
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let table = MarkViews { buffer, gpu, data: data.cast(), size };
        for at in 0..=size {
            table.write(at, victory_shader::emit::MARK_SINK_ENTRY);
        }
        Some(table)
    }

    /// The entry of slot `to` is `entry` (past the heap: nothing).
    pub(crate) fn write(&self, to: u32, entry: [u32; 2]) {
        if to > self.size {
            return;
        }
        // SAFETY: inside the mapping. Shaders read it while it is written,
        // as the descriptor beside it: each dword is one the slot had.
        unsafe {
            let at = self.data.add(to as usize * 2);
            at.write_volatile(entry[0]);
            at.add(1).write_volatile(entry[1]);
        }
    }

    /// The entry of slot `at` (tests).
    #[cfg(test)]
    pub(crate) fn read(&self, at: u32) -> [u32; 2] {
        assert!(at <= self.size);
        // SAFETY: inside the mapping.
        unsafe { [self.data.add(at as usize * 2).read_volatile(), self.data.add(at as usize * 2 + 1).read_volatile()] }
    }

    /// GPU address of the table.
    pub(crate) fn gpu(&self) -> u64 {
        self.gpu
    }

    /// Its last index, the sink's: the heap's descriptor count
    /// (`USER_MARK_VIEWS_LAST`).
    pub(crate) fn last(&self) -> u32 {
        self.size
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }
}

/// The free runs of MARKS dwords given to copies (`Shadow::mark_base`):
/// sorted, apart, none touching another. Dword 0 is never given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MarkRuns {
    free: Vec<(u32, u32)>,
}

impl MarkRuns {
    /// All the marks of copies free (dwords 1 to `MARK_DWORDS - 1`).
    pub(crate) fn new() -> MarkRuns {
        MarkRuns { free: vec![(1, victory_shader::emit::MARK_DWORDS - 1)] }
    }

    /// `n` dwords from the first free run that holds them: the first's
    /// index; `None` if none does.
    pub(crate) fn take(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return None;
        }
        let i = self.free.iter().position(|&(_, len)| len >= n)?;
        let (first, len) = self.free[i];
        if len == n {
            self.free.remove(i);
        } else {
            self.free[i] = (first + n, len - n);
        }
        Some(first)
    }

    /// `n` dwords from `first` (a [`MarkRuns::take`] of them) are free again.
    pub(crate) fn give(&mut self, first: u32, n: u32) {
        if n == 0 {
            return;
        }
        let i = self.free.partition_point(|&(at, _)| at < first);
        self.free.insert(i, (first, n));
        // Joined with the run after it, then with the one before.
        if let Some(&(next, more)) = self.free.get(i + 1)
            && first + n == next
        {
            self.free[i].1 += more;
            self.free.remove(i + 1);
        }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == first {
            self.free[i - 1].1 += self.free[i].1;
            self.free.remove(i);
        }
    }

    /// Free dwords.
    pub(crate) fn free(&self) -> u64 {
        self.free.iter().map(|&(_, n)| u64::from(n)).sum()
    }
}

static RUNS: std::sync::Mutex<Option<MarkRuns>> = std::sync::Mutex::new(None);

/// The MARKS dwords of a copy of `len` bytes of title memory from `start`
/// on: one per piece it touches, and one more.
pub(crate) fn run_dwords(start: u64, len: u64) -> u32 {
    let piece = u64::from(victory_shader::emit::MARK_PIECE_BYTES);
    u32::try_from((start % piece + len).div_ceil(piece) + 1).unwrap_or(u32::MAX)
}

/// A run of `n` MARKS dwords for a copy: its first, or `None` when they are
/// all given (the copy's marks then go to the sink).
pub(crate) fn take_run(n: u32) -> Option<u32> {
    let mut runs = RUNS.lock().unwrap_or_else(|e| e.into_inner());
    runs.get_or_insert_with(MarkRuns::new).take(n)
}

/// A copy's run, given back once every submission running when the copy
/// went has finished (a shader of one may still store to it).
pub(crate) struct MarkRun {
    pub(crate) first: u32,
    pub(crate) n: u32,
}

impl Drop for MarkRun {
    fn drop(&mut self) {
        let mut runs = RUNS.lock().unwrap_or_else(|e| e.into_inner());
        runs.get_or_insert_with(MarkRuns::new).give(self.first, self.n);
    }
}

/// Whether the compare honours marks (`VICTORY_MARKS_HONOUR=1`; off by
/// default; read per submission, so that `VICTORY_AB` flips it in a run).
/// Never with CHECK on ([`check`]), which counts what honouring would do.
/// Honoured or not, the compare keeps the marks of copies that have them;
/// honoured, a piece whose mark is 0 and which is not unsure is not read.
pub(crate) fn honour() -> bool {
    if check() {
        return false;
    }
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick(victory_shader::emit::MARKS_HONOUR_SWITCH) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(victory_shader::emit::MARKS_HONOUR_SWITCH).is_some_and(|v| v == "1"))
}

/// Whether CHECK counts what honouring would do (`VICTORY_MARKS_CHECK=1`;
/// flippable while the title runs with `VICTORY_AB`; marks not honoured
/// then). The counts: [`check::read_back`], where the compare's results are
/// read.
pub(crate) fn check() -> bool {
    check::on()
}

/// One run of pieces of a copy the compare goes over, each piece of a
/// submission's plan in one run only.
#[derive(Clone)]
pub(crate) struct CompareRun {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    /// The first piece's dword in the compare's results.
    pub(crate) at: u32,
    /// The compare's mode (0 hash only, 1 compare, 2 compare and store).
    pub(crate) mode: u32,
    /// [`KIND_FULL`] or [`KIND_HONOURED`].
    pub(crate) kind: u32,
}

/// One range of a copy fetched where its pieces differ: today's byte spans.
#[derive(Clone)]
pub(crate) struct FetchRange {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) from: usize,
    pub(crate) to: usize,
    /// Looked at only (`crate::picked`): not landed.
    pub(crate) picked: bool,
}

/// The dword of `runs`' results that holds piece `piece` of `copy`, if a run
/// has it.
pub(crate) fn slot_of(runs: &[CompareRun], copy: &Shadow, piece: u32) -> Option<u32> {
    runs.iter()
        .find(|r| std::ptr::eq(Arc::as_ptr(&r.shadow), copy) && (r.first..r.first + r.pieces).contains(&piece))
        .map(|r| r.at + piece - r.first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missed_layout_holds_counters_cursor_and_ring() {
        assert_eq!(MISSED, 6 + 1 + 255 * 3);
        assert!(MISSED_FULL_CHANGED < MISSED_COUNTERS);
        assert_eq!(victory_shader::emit::mark_index(mark_entry(None, 0x1_0000, 4), 0), victory_shader::emit::MARK_SINK);
    }

    /// A copy for these tests, of `len` bytes from title address `start`,
    /// with its marks from `base` (0: none). (Never dropped; each test sets
    /// its marks back to none anyway, as a copy that goes gives its run back.)
    fn copy(start: u64, len: u64, base: u32) -> Arc<Shadow> {
        let data = Box::leak(vec![0u8; 16].into_boxed_slice()).as_mut_ptr();
        let shadow = Shadow::unbacked(start, data, len, true);
        shadow.marks.store(base, std::sync::atomic::Ordering::Relaxed);
        shadow
    }

    /// Every byte a view's entry marks is the compare's piece of that byte
    /// (`Shadow::card_piece_of`), counted from the copy's run: copies at
    /// starts on 16 bytes anywhere in a piece, views anywhere in them, with
    /// elements of any width.
    #[test]
    fn entries_mark_the_pieces_the_compare_cuts() {
        use victory_shader::emit::mark_index;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |most: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % most
        };
        for _ in 0..64 {
            let start = 0x7_0000_0000 + next(1 << 20) * 16;
            let len = 1 + next(8 << 20);
            let base = 1 + next(1000) as u32;
            let s = copy(start, len, base);
            assert_eq!(s.mark_base(), Some(base));
            assert!(run_dwords(start, len) > s.card_piece_of(len as usize - 1));
            for _ in 0..32 {
                let view = next(len);
                let unit = [1, 2, 4, 12, 16, 48][next(6) as usize] as u32;
                let entry = mark_entry(Some(&*s), s.buffer_gpu() + view, unit);
                assert_eq!(entry[1] >> 16, unit);
                for _ in 0..8 {
                    let b = next(len - view);
                    let piece = s.card_piece_of((view + b) as usize);
                    assert_eq!(mark_index(entry, b as u32), base + piece, "start {start:#x} view {view:#x} byte {b:#x}");
                }
            }
            s.marks.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The sink: no copy, a copy without marks, a view past the copy, or
    /// elements too wide for the entry.
    #[test]
    fn entries_without_marks_are_the_sinks() {
        use victory_shader::emit::MARK_SINK_ENTRY;
        let s = copy(0x8_0000_0000, 1 << 20, 0);
        assert_eq!(mark_entry(Some(&*s), s.buffer_gpu(), 4), MARK_SINK_ENTRY);
        assert_eq!(mark_entry(None, 0, 4), MARK_SINK_ENTRY);
        let s = copy(0x8_0010_0000, 1 << 20, 5);
        assert_ne!(mark_entry(Some(&*s), s.buffer_gpu(), 4), MARK_SINK_ENTRY);
        assert_ne!(mark_entry(Some(&*s), s.buffer_gpu() + (1 << 20), 4), MARK_SINK_ENTRY, "an empty view at the end");
        assert_eq!(mark_entry(Some(&*s), s.buffer_gpu() + (1 << 20) + 1, 4), MARK_SINK_ENTRY);
        assert_eq!(mark_entry(Some(&*s), s.buffer_gpu(), 1 << 16), MARK_SINK_ENTRY);
        assert_eq!(mark_entry(Some(&*s), s.buffer_gpu(), 0), MARK_SINK_ENTRY, "elements of unknown bytes");
        s.marks.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// A root UAV at an address not on 16 bytes is bound from the 16 bytes
    /// below, and the shader adds the rest: its marks are counted from there
    /// (`RootBound::view_gpu`), so a store just past a piece's end marks the
    /// next piece and one just before it this one.
    #[test]
    fn root_views_mark_from_the_aligned_byte_they_are_bound_at() {
        use victory_shader::emit::mark_index;
        let start = 0x9_0000_0000u64 + 0x30;
        let s = copy(start, 4 << 20, 40);
        // 8 bytes before the copy's second piece, 4 past a multiple of 16.
        let a = start - start % 65536 + 65536 - 12;
        let bound = root_view_gpu(s.buffer_gpu(), s.gpu(a));
        assert_eq!(bound % 16, s.buffer_gpu() % 16);
        let bias = (s.gpu(a) - bound) as u32;
        assert_eq!(bias, 4);
        let entry = mark_entry(Some(&*s), bound, 1);
        for k in [0u32, 8, 11, 12, 13, 100] {
            let piece = s.card_piece_of((a - start) as usize + k as usize);
            assert_eq!(mark_index(entry, bias + k), 40 + piece, "byte {k} of the title's view");
        }
        // Counted from the address itself instead, the store at the piece's
        // edge would mark the wrong piece.
        let wrong = mark_entry(Some(&*s), s.gpu(a), 1);
        assert_ne!(mark_index(wrong, bias + 8), 40 + s.card_piece_of((a - start) as usize + 8));
        s.marks.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Runs of MARKS are taken first fit, given back joined, and never
    /// overlap; dword 0 is never given.
    #[test]
    fn mark_runs_are_taken_and_given_back() {
        let mut runs = MarkRuns::new();
        let all = runs.free();
        assert_eq!(all, u64::from(victory_shader::emit::MARK_DWORDS) - 1);
        let a = runs.take(10).unwrap();
        let b = runs.take(5).unwrap();
        let c = runs.take(7).unwrap();
        assert_eq!((a, b, c), (1, 11, 16));
        assert_eq!(runs.take(0), None);
        runs.give(b, 5);
        // First fit: the hole, then past it.
        assert_eq!(runs.take(3), Some(11));
        assert_eq!(runs.take(3), Some(23));
        runs.give(11, 3);
        runs.give(a, 10);
        runs.give(c, 7);
        runs.give(23, 3);
        assert_eq!(runs, MarkRuns::new(), "all joined again");
        assert_eq!(runs.take(victory_shader::emit::MARK_DWORDS), None);
        let most = runs.take(victory_shader::emit::MARK_DWORDS - 1).unwrap();
        assert_eq!(most, 1);
        assert_eq!(runs.take(1), None, "all given");
        runs.give(most, victory_shader::emit::MARK_DWORDS - 1);
        assert_eq!(runs.free(), all);
        // A copy's run: a dword per piece it touches, and one more.
        assert_eq!(run_dwords(0, 1), 2);
        assert_eq!(run_dwords(65535, 2), 3);
        assert_eq!(run_dwords(0x10, 65536), 3);
    }

    /// A view heap's table of marks: an entry per descriptor and the sink's
    /// after them, all the sink's at first; past it nothing is written.
    #[test]
    fn mark_tables_start_as_sinks() {
        use victory_shader::emit::MARK_SINK_ENTRY;
        let Some(table) = MarkViews::new(100) else {
            return; // no host GPU here
        };
        assert_eq!(table.last(), 100);
        for at in 0..=100 {
            assert_eq!(table.read(at), MARK_SINK_ENTRY);
        }
        table.write(7, [3, 0x10_0040]);
        table.write(101, [9, 9]);
        assert_eq!(table.read(7), [3, 0x10_0040]);
        assert_eq!(table.read(100), MARK_SINK_ENTRY);
        assert_ne!(table.gpu(), 0);
        assert_ne!(sink_views_gpu(), 0);
    }
}
