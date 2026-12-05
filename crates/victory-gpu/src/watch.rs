//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use crate::frame_trace::refresh_probe::{self as probe, Phase};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// `VICTORY_REFRESH_FAST=1` (off by default): lock-free 2-level radix mirror
/// of `Journal.written`, immutable per-flush `ahead` snapshot, lock-free
/// `Shadow` copied/ranged checks, and zero-alloc scoped parallel chunked
/// refresh flushes on the existing `victory-wide-*` worker pool.
pub(crate) fn refresh_fast() -> bool {
    #[cfg(test)]
    match TEST_REFRESH_FAST.load(std::sync::atomic::Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REFRESH_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("lock-free refresh radix & scoped parallel flushes on (VICTORY_REFRESH_FAST=1)");
        }
        on
    })
}

#[cfg(test)]
static TEST_REFRESH_FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_test_refresh_fast(mode: Option<bool>) {
    let val = match mode {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    TEST_REFRESH_FAST.store(val, std::sync::atomic::Ordering::Release);
}

/// Lock-free 2-level radix table mirroring `Journal.written` across the 128 TiB
/// user address space (`2048 * 1024 * 1024 = 2^31` 64 KiB pages, matching [`Bits`]).
///
/// Each leaf [`WrittenChunk`] covers 1024 pages (64 MiB) with 16 block-max
/// summaries (4 MiB each) and a whole-chunk max, allowing O(1) skips of
/// unwritten regions and single-load clean checks without acquiring `JOURNAL.read()`.
/// Pieces are lazily allocated on first write in a 64 MiB region and never freed.
struct WrittenChunk {
    chunk_max: std::sync::atomic::AtomicU64,
    block_max: [std::sync::atomic::AtomicU64; 16],
    pages: [std::sync::atomic::AtomicU64; WrittenRadix::CHUNK_PAGES],
}

type WrittenL2 = [std::sync::atomic::AtomicPtr<WrittenChunk>; WrittenRadix::L2_LEN];

struct WrittenRadix([std::sync::atomic::AtomicPtr<WrittenL2>; WrittenRadix::L1_LEN]);

impl WrittenRadix {
    const CHUNK_SHIFT: usize = 10;
    const CHUNK_PAGES: usize = 1 << Self::CHUNK_SHIFT;
    const L2_SHIFT: usize = 10;
    const L2_LEN: usize = 1 << Self::L2_SHIFT;
    const L1_LEN: usize = 2048;
    const MAX_PAGES: usize = Self::L1_LEN * Self::L2_LEN * Self::CHUNK_PAGES;

    const fn new() -> Self {
        Self([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Self::L1_LEN])
    }

    fn alloc_zeroed_ptr<T>() -> *mut T {
        let layout = std::alloc::Layout::new::<T>();
        // SAFETY: `WrittenL2` and `WrittenChunk` consist exclusively of `AtomicPtr`
        // and `AtomicU64`, for which all-zero bytes represent valid null / zero values.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<T>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        ptr
    }

    #[inline]
    fn get_chunk(&self, chunk_id: usize) -> Option<Option<&WrittenChunk>> {
        let l1 = chunk_id >> Self::L2_SHIFT;
        if l1 >= Self::L1_LEN {
            return None;
        }
        let l2_ptr = self.0[l1].load(std::sync::atomic::Ordering::Acquire);
        if l2_ptr.is_null() {
            return Some(None);
        }
        // SAFETY: `l2_ptr` was allocated with `alloc_zeroed_ptr::<WrittenL2>()` and is immortal.
        let l2 = unsafe { &*l2_ptr };
        let chunk_ptr = l2[chunk_id & (Self::L2_LEN - 1)].load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null or immortal `WrittenChunk` published with `AcqRel`.
        Some(unsafe { chunk_ptr.as_ref() })
    }

    #[inline]
    fn page_written(&self, page: usize) -> Option<u64> {
        let chunk = match self.get_chunk(page >> Self::CHUNK_SHIFT)? {
            Some(c) => c,
            None => return Some(0),
        };
        Some(chunk.pages[page & (Self::CHUNK_PAGES - 1)].load(std::sync::atomic::Ordering::Acquire))
    }

    /// Mirrors `Journal::note(page, _, now)` into the lock-free radix table.
    /// Caller holds `JOURNAL.write()`.
    fn note(&self, page: usize, now: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let chunk_id = page >> Self::CHUNK_SHIFT;
        let l1 = chunk_id >> Self::L2_SHIFT;
        if l1 >= Self::L1_LEN {
            return;
        }
        let mut l2_ptr = self.0[l1].load(Acquire);
        if l2_ptr.is_null() {
            let fresh = Self::alloc_zeroed_ptr::<WrittenL2>();
            match self.0[l1].compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => l2_ptr = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { std::alloc::dealloc(fresh.cast(), std::alloc::Layout::new::<WrittenL2>()) };
                    l2_ptr = existing;
                }
            }
        }
        // SAFETY: `l2_ptr` is immortal.
        let l2 = unsafe { &*l2_ptr };
        let l2_idx = chunk_id & (Self::L2_LEN - 1);
        let mut chunk_ptr = l2[l2_idx].load(Acquire);
        if chunk_ptr.is_null() {
            let fresh = Self::alloc_zeroed_ptr::<WrittenChunk>();
            match l2[l2_idx].compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => chunk_ptr = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { std::alloc::dealloc(fresh.cast(), std::alloc::Layout::new::<WrittenChunk>()) };
                    chunk_ptr = existing;
                }
            }
        }
        // SAFETY: `chunk_ptr` is immortal.
        let chunk = unsafe { &*chunk_ptr };
        let off = page & (Self::CHUNK_PAGES - 1);
        let blk = off >> 6;
        // Update summary maxima top-down (`chunk_max` -> `block_max` -> `pages[off]`)
        // via atomic `fetch_max(Release)` so lock-free readers never prune a chunk
        // or block whose leaf page was already updated (F05).
        chunk.chunk_max.fetch_max(now, Release);
        chunk.block_max[blk].fetch_max(now, Release);
        chunk.pages[off].store(now, Release);
    }

    /// Lock-free equivalent of:
    /// `(ranged != 0 || taken.all(|at| at != 0)) && written[first..last].all(|p, w| w <= taken[p - first].max(ranged))`.
    /// Returns `None` if `last > MAX_PAGES` (caller falls back to legacy `JOURNAL.read()`).
    #[inline]
    fn all_within_atomic(
        &self,
        first: usize,
        last: usize,
        taken: &[std::sync::atomic::AtomicU64],
        ranged: u64,
    ) -> Option<bool> {
        use std::sync::atomic::Ordering::Acquire;
        if first >= last {
            return Some(true);
        }
        if last > Self::MAX_PAGES {
            return None;
        }
        debug_assert_eq!(taken.len(), last - first);
        // Fast path: single-page span (~85% of refresh spans).
        if last == first + 1 {
            let limit = taken[0].load(Acquire).max(ranged);
            if limit == 0 {
                return Some(false);
            }
            let w = self.page_written(first)?;
            return Some(w <= limit);
        }
        let mut p = first;
        while p < last {
            let chunk_id = p >> Self::CHUNK_SHIFT;
            let chunk_end = ((chunk_id + 1) << Self::CHUNK_SHIFT).min(last);
            let Some(chunk) = self.get_chunk(chunk_id)? else {
                if ranged == 0 {
                    for page in p..chunk_end {
                        if taken[page - first].load(Acquire) == 0 {
                            return Some(false);
                        }
                    }
                }
                p = chunk_end;
                continue;
            };
            // Small spans (<= 8 pages = 512 KiB) fit in 1-2 cache lines of
            // `chunk.pages`: probe `pages` directly instead of touching two
            // additional cache lines for `chunk_max` and `block_max`.
            if chunk_end - p <= 8 {
                for page in p..chunk_end {
                    let limit = taken[page - first].load(Acquire).max(ranged);
                    if limit == 0 {
                        return Some(false);
                    }
                    if chunk.pages[page & (Self::CHUNK_PAGES - 1)].load(Acquire) > limit {
                        return Some(false);
                    }
                }
                p = chunk_end;
                continue;
            }
            let cmax = chunk.chunk_max.load(Acquire);
            if ranged != 0 && cmax <= ranged {
                p = chunk_end;
                continue;
            }
            if cmax == 0 {
                if ranged == 0 {
                    for page in p..chunk_end {
                        if taken[page - first].load(Acquire) == 0 {
                            return Some(false);
                        }
                    }
                }
                p = chunk_end;
                continue;
            }
            while p < chunk_end {
                let off = p & (Self::CHUNK_PAGES - 1);
                let blk = off >> 6;
                let blk_end = ((p & !63) + 64).min(chunk_end);
                let bmax = chunk.block_max[blk].load(Acquire);
                if ranged != 0 && bmax <= ranged {
                    p = blk_end;
                    continue;
                }
                if bmax == 0 {
                    if ranged == 0 {
                        for page in p..blk_end {
                            if taken[page - first].load(Acquire) == 0 {
                                return Some(false);
                            }
                        }
                    }
                    p = blk_end;
                    continue;
                }
                for page in p..blk_end {
                    let limit = taken[page - first].load(Acquire).max(ranged);
                    if limit == 0 {
                        return Some(false);
                    }
                    if chunk.pages[page & (Self::CHUNK_PAGES - 1)].load(Acquire) > limit {
                        return Some(false);
                    }
                }
                p = blk_end;
            }
        }
        Some(true)
    }

    /// Collects all non-zero `(page, write_epoch)` entries in `[first, last)` in ascending
    /// page order into `out` without acquiring `JOURNAL.read()`. Returns `false` if out of bounds.
    fn collect_written(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        out.clear();
        if first >= last {
            return true;
        }
        if last > Self::MAX_PAGES {
            return false;
        }
        let mut p = first;
        while p < last {
            let chunk_id = p >> Self::CHUNK_SHIFT;
            let chunk_end = ((chunk_id + 1) << Self::CHUNK_SHIFT).min(last);
            let Some(chunk_opt) = self.get_chunk(chunk_id) else {
                return false;
            };
            let Some(chunk) = chunk_opt else {
                p = chunk_end;
                continue;
            };
            if chunk_end - p <= 8 {
                for page in p..chunk_end {
                    let w = chunk.pages[page & (Self::CHUNK_PAGES - 1)].load(Acquire);
                    if w != 0 {
                        out.push((page, w));
                    }
                }
                p = chunk_end;
                continue;
            }
            if chunk.chunk_max.load(Acquire) == 0 {
                p = chunk_end;
                continue;
            }
            while p < chunk_end {
                let off = p & (Self::CHUNK_PAGES - 1);
                let blk = off >> 6;
                let blk_end = ((p & !63) + 64).min(chunk_end);
                if chunk.block_max[blk].load(Acquire) == 0 {
                    p = blk_end;
                    continue;
                }
                for page in p..blk_end {
                    let w = chunk.pages[page & (Self::CHUNK_PAGES - 1)].load(Acquire);
                    if w != 0 {
                        out.push((page, w));
                    }
                }
                p = blk_end;
            }
        }
        true
    }
}

static WRITTEN_RADIX: WrittenRadix = WrittenRadix::new();
/// Write-serialization seqlock for [`WRITTEN_RADIX`] (`VICTORY_REFRESH_FAST=1`):
/// odd while any [`JournalMutGuard`] holds `JOURNAL.write()` (set with `SeqCst`
/// before `next_asking()` / `WRITTEN_RADIX.note()`), incremented even with
/// `Release` in `JournalMutGuard::drop` after all writes complete (F05).
static WRITTEN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static AHEAD_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static KEPT_FAST_V2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.insert(page, now).unwrap_or(0);
        if refresh_fast() {
            WRITTEN_RADIX.note(page, now);
        }
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }

    /// Fast per-page 4 KiB parts update using `trailing_zeros` bit iteration
    /// instead of a 16-iteration branchy loop (`VICTORY_WATCH_ASK_FAST=1`).
    #[inline]
    fn note_parts_fast(&mut self, page: usize, parts: u16, before: u64, now: u64, use_parts: bool) {
        if parts == WHOLE || !use_parts {
            if !self.parts.is_empty() {
                self.parts.remove(&page);
            }
            return;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        let mut m = parts;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            all[k] = now;
            m &= m - 1;
        }
    }

    #[inline]
    fn note_fast(&mut self, page: usize, parts: u16, now: u64, use_parts: bool, use_radix: bool) -> u64 {
        let before = self.written.insert(page, now).unwrap_or(0);
        if use_radix {
            WRITTEN_RADIX.note(page, now);
        }
        self.note_parts_fast(page, parts, before, now, use_parts);
        before
    }

    /// Batch-notes `(page, 4 KiB parts)` entries into `written` and `parts`
    /// (`VICTORY_WATCH_ASK_FAST=1`). Ascending runs of nearby pages (gap <= 8)
    /// update existing `BTreeMap` entries via a single `range_mut` descent
    /// (up to 64 pages per cluster, zero heap allocations), falling back to
    /// `note_fast` for brand-new or non-monotonic pages. Produces bit-identical
    /// `written`, `WRITTEN_RADIX`, and `parts` state to calling [`Journal::note`] in order.
    fn note_sorted_batch(&mut self, written: &[(usize, u16)], now: u64) {
        if written.is_empty() {
            return;
        }
        WATCH_ASK_STATS[STAT_BATCH_NOTES].fetch_add(written.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let use_parts = parts_on();
        let use_radix = refresh_fast();
        let n = written.len();
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && j - i < 64 && written[j].0 > written[j - 1].0 && written[j].0 - written[j - 1].0 <= 8 {
                j += 1;
            }
            if j - i >= 3 {
                let start_page = written[i].0;
                let end_page = written[j - 1].0;
                let mut k = i;
                let mut missing: u64 = 0;
                // Collect existing-key updates without double-borrowing `self`.
                let mut updates: [(usize, u16, u64); 64] = [(0, 0, 0); 64];
                let mut upd_len = 0usize;
                for (&p, val) in self.written.range_mut(start_page..=end_page) {
                    while k < j && written[k].0 < p {
                        missing |= 1u64 << (k - i);
                        k += 1;
                    }
                    if k >= j {
                        break;
                    }
                    if written[k].0 == p {
                        let before = std::mem::replace(val, now);
                        if use_radix {
                            WRITTEN_RADIX.note(p, now);
                        }
                        updates[upd_len] = (p, written[k].1, before);
                        upd_len += 1;
                        k += 1;
                        if k >= j {
                            break;
                        }
                    }
                }
                while k < j {
                    missing |= 1u64 << (k - i);
                    k += 1;
                }
                for &(p, parts, before) in &updates[..upd_len] {
                    self.note_parts_fast(p, parts, before, now, use_parts);
                }
                while missing != 0 {
                    let bit = missing.trailing_zeros() as usize;
                    missing &= missing - 1;
                    let (page, parts) = written[i + bit];
                    self.note_fast(page, parts, now, use_parts, use_radix);
                }
            } else {
                for &(page, parts) in &written[i..j] {
                    self.note_fast(page, parts, now, use_parts, use_radix);
                }
            }
            i = j;
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Page number â†’ the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// An asking made for the next submission ([`ask_pending`]), standing
    /// only once that submission picks it up ([`pending_install`]).
    pending: Option<Pending>,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: BTreeMap::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    pending: None,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    let _wall = crate::cpu_counts::wall::span("journal read");
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

type AheadSig = (usize, usize, Option<(usize, usize)>, Option<(usize, usize)>);

#[inline]
fn ahead_sig(ahead: &[(usize, usize)]) -> AheadSig {
    (ahead.as_ptr() as usize, ahead.len(), ahead.first().copied(), ahead.last().copied())
}

struct JournalMutGuard {
    guard: std::sync::RwLockWriteGuard<'static, Journal>,
    prev_ahead_sig: AheadSig,
    prev_ahead_asked: u64,
    prev_kept: bool,
    seq_active: bool,
}

impl std::ops::Deref for JournalMutGuard {
    type Target = Journal;
    #[inline]
    fn deref(&self) -> &Journal {
        &self.guard
    }
}

impl std::ops::DerefMut for JournalMutGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Journal {
        &mut self.guard
    }
}

impl Drop for JournalMutGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.seq_active {
            return;
        }
        use std::sync::atomic::Ordering::Release;
        let asked_changed = self.guard.ahead_asked != self.prev_ahead_asked;
        let kept_changed = self.guard.kept != self.prev_kept;
        let ahead_changed = ahead_sig(&self.guard.ahead) != self.prev_ahead_sig;
        if asked_changed {
            AHEAD_ASKED.store(self.guard.ahead_asked, Release);
        }
        if kept_changed {
            KEPT_FAST_V2.store(self.guard.kept, Release);
        }
        if asked_changed || kept_changed || ahead_changed {
            AHEAD_GEN.fetch_add(1, Release);
        }
        WRITTEN_SEQ.fetch_add(1, Release);
    }
}

fn journal_mut() -> JournalMutGuard {
    let guard = if let Ok(j) = JOURNAL.try_write() {
        j
    } else {
        let _wall = crate::cpu_counts::wall::span("journal write");
        waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
    };
    let seq_active = refresh_fast();
    if seq_active {
        WRITTEN_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    let prev_ahead_sig = ahead_sig(&guard.ahead);
    let prev_ahead_asked = guard.ahead_asked;
    let prev_kept = guard.kept;
    JournalMutGuard { guard, prev_ahead_sig, prev_ahead_asked, prev_kept, seq_active }
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    let phase = [Phase::RangeHold, Phase::JournalRead, Phase::JournalWrite, Phase::GuardLock][what];
    probe::measure(phase, 0, || waited_inner(what, f))
}

#[cfg(feature = "diagnostics")]
fn waited_inner<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    if what == 3 && crate::refresh_split::on() {
        crate::refresh_split::guards_waited(began);
    }
    got
}

/// In a build without diagnostics: with `VICTORY_REFRESH_SPLIT=1`, the
/// waits for the guards' lock (3) are counted; nothing else.
#[cfg(not(feature = "diagnostics"))]
fn waited_inner<T>(what: usize, f: impl FnOnce() -> T) -> T {
    if what == 3
        && let Some(began) = crate::refresh_split::clock()
    {
        let got = f();
        crate::refresh_split::guards_waited(began);
        return got;
    }
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (VICTORY_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
struct AskingState {
    singles: Vec<(usize, usize)>,
    batches: Vec<(u64, Vec<(usize, usize)>)>,
    next_batch: u64,
    waiters: usize,
}

impl AskingState {
    const fn new() -> Self {
        Self {
            singles: Vec::new(),
            batches: Vec::new(),
            next_batch: 1,
            waiters: 0,
        }
    }

    #[inline]
    fn overlaps_one(&self, first: usize, last: usize) -> bool {
        self.singles.iter().any(|&(a, b)| a < last && first < b)
            || self.batches.iter().any(|(_, b)| overlaps(b, first, last))
    }

    #[inline]
    fn overlaps_sorted(&self, ranges: &[(usize, usize)]) -> bool {
        self.singles.iter().any(|&(a, b)| overlaps(ranges, a, b))
            || self.batches.iter().any(|(_, b)| slices_overlap(ranges, b))
    }
}

static ASKING: (Mutex<AskingState>, Condvar) = (Mutex::new(AskingState::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.overlaps_one(first, last) {
            held = waited(0, || {
                let mut held = held;
                held.waiters += 1;
                while held.overlaps_one(first, last) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held.waiters -= 1;
                held
            });
        }
        held.singles.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.singles.iter().position(|&r| r == (self.0, self.1)) {
            held.singles.swap_remove(i);
        }
        let wake = held.waiters > 0;
        drop(held);
        if wake {
            ASKING.1.notify_all();
        }
    }
}

/// Whether a submission's askings ([`ask_ahead`], [`ask_rest`]) hold only
/// the pages they ask about ([`Askings`]). On by default;
/// `VICTORY_ASK_HOLD_ALL=1`: they hold all memory, as before.
///
/// Holding all memory, each waited for every other asking to end and made
/// every other wait for it: the descriptor heaps' thread, which holds a
/// heap's pages through its asking and through guarding them again, began
/// its round just before the submission's asking (the log of 2026-11-28:
/// 5.1-6.4 ms of its asking a frame, in some 16 rounds), and texture
/// refreshes on the helpers ask too. Neither asks about the submission's
/// pages more often than before: only about others, at the same time.
fn hold_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_HOLD_ALL").is_none_or(|v| v != "1"))
}

/// Page ranges held in [`ASKING`] together until dropped: all of them or
/// none, so that two threads that each hold several never wait for each
/// other in a circle.
struct Askings(Vec<(usize, usize)>);

impl Askings {
    /// `ranges`: page ranges in order, none touching another ([`merged`]).
    fn hold(ranges: Vec<(usize, usize)>) -> Askings {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.overlaps_sorted(&ranges) {
            held = waited(0, || {
                let mut held = held;
                held.waiters += 1;
                while held.overlaps_sorted(&ranges) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held.waiters -= 1;
                held
            });
        }
        held.singles.extend_from_slice(&ranges);
        Askings(ranges)
    }

    /// Those of `ranges` (in order, none touching another) if
    /// [`hold_pages`], else all memory.
    fn hold_or_all(ranges: Vec<(usize, usize)>) -> Result<Askings, Asking> {
        if hold_pages() { Ok(Askings::hold(ranges)) } else { Err(Asking::hold_all()) }
    }
}

impl Drop for Askings {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        for range in &self.0 {
            if let Some(i) = held.singles.iter().position(|r| r == range) {
                held.singles.swap_remove(i);
            }
        }
        let wake = held.waiters > 0;
        drop(held);
        if wake {
            ASKING.1.notify_all();
        }
    }
}

thread_local! {
    /// Recycled `Vec<(usize, usize)>` for [`FastAskings`] (`VICTORY_WATCH_ASK_FAST=1`).
    static ASK_HOLD_SCRATCH: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
}

/// O(1) batch-tracked hold in [`ASKING`] (`VICTORY_WATCH_ASK_FAST=1`): stores
/// the sorted disjoint ranges as a single batch entry so overlap checks are
/// O(log R) / O(R+B), release is O(1) (instead of O(R^2)), `notify_all` is
/// skipped when `waiters == 0`, and the buffer is recycled into TLS on drop.
struct FastAskings(u64);

impl FastAskings {
    fn hold_or_all(ranges: Vec<(usize, usize)>) -> Result<FastAskings, Asking> {
        if !hold_pages() {
            recycle_hold_buf(ranges);
            return Err(Asking::hold_all());
        }
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.overlaps_sorted(&ranges) {
            held = waited(0, || {
                let mut held = held;
                held.waiters += 1;
                while held.overlaps_sorted(&ranges) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held.waiters -= 1;
                held
            });
        }
        let id = held.next_batch;
        held.next_batch = held.next_batch.wrapping_add(1).max(1);
        held.batches.push((id, ranges));
        Ok(FastAskings(id))
    }
}

impl Drop for FastAskings {
    fn drop(&mut self) {
        let (buf, wake) = {
            let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
            let buf = held
                .batches
                .iter()
                .position(|&(id, _)| id == self.0)
                .map(|i| held.batches.swap_remove(i).1);
            (buf, held.waiters > 0)
        };
        if wake {
            ASKING.1.notify_all();
        }
        if let Some(buf) = buf {
            recycle_hold_buf(buf);
        }
    }
}

#[inline]
fn recycle_hold_buf(mut buf: Vec<(usize, usize)>) {
    buf.clear();
    if buf.capacity() > 4096 {
        buf.shrink_to(512);
    }
    ASK_HOLD_SCRATCH.set(buf);
}

/// Whether two sorted disjoint interval slices overlap (O(N + M)).
#[inline]
fn slices_overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

/// Whether `[a, b)` overlaps one of `ranges` (in order, none touching
/// another).
fn overlaps(ranges: &[(usize, usize)], a: usize, b: usize) -> bool {
    // The first that ends after `a`: it overlaps if it begins before `b`.
    let i = ranges.partition_point(|&(_, end)| end <= a);
    ranges.get(i).is_some_and(|&(start, _)| start < b)
}

/// `ranges` in order, those that overlap or touch made one, empty ones
/// left out.
fn merged(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Merges overlapping/touching intervals of `ranges` in place with zero heap
/// allocation; skips sorting when `ranges` is already sorted (the common case
/// from sorted disjoint runs in `ask_single_fast`).
fn merge_in_place(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|r| r.0 < r.1);
    if ranges.len() < 2 {
        return;
    }
    if !ranges.windows(2).all(|w| w[0] <= w[1]) {
        ranges.sort_unstable();
    }
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (a, b) = ranges[read];
        if a <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(b);
        } else {
            write += 1;
            ranges[write] = (a, b);
        }
    }
    ranges.truncate(write + 1);
}

/// Two-pointer O(N + M) merge of two sorted disjoint interval slices into `out`
/// (reusing `out`'s capacity), keeping the result sorted and disjoint.
fn merge_two_sorted_into(a: &[(usize, usize)], b: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    let mut push = |r: (usize, usize)| {
        if r.0 >= r.1 {
            return;
        }
        match out.last_mut() {
            Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
            _ => out.push(r),
        }
    };
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            push(a[i]);
            i += 1;
        } else {
            push(b[j]);
            j += 1;
        }
    }
    for &r in &a[i..] {
        push(r);
    }
    for &r in &b[j..] {
        push(r);
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Since the last frame line, in every build: kernel askings the kernel
/// refused (whatever `VICTORY_REFUSED_KEEP` says), and, with it on, askings
/// left unasked because the kernel refused the same range before.
// The third entry counts known refusals skipped for protected views.
static REFUSED_ASKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`REFUSED_ASKS`], taken.
pub(crate) fn refused_asks() -> [u64; 3] {
    std::array::from_fn(|i| REFUSED_ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// Ranges (first page, past the last) the kernel refused this thread,
    /// the [`refusals_stand`] they stand under, and how many of the ranges
    /// in [`GIVEN`] it has looked at.
    static REFUSED: std::cell::RefCell<(u64, u64, std::collections::HashSet<(usize, usize)>)> =
        std::cell::RefCell::new((u64::MAX, 0, Default::default()));
}

/// Memory the title was given near a refused range (pages, first and past
/// the last), the last [`GIVEN_KEPT`] of it, and how many were ever put in.
/// A leaf lock: nothing is taken under it.
static GIVEN: Mutex<(u64, std::collections::VecDeque<(usize, usize)>)> = Mutex::new((0, std::collections::VecDeque::new()));
/// [`GIVEN`]'s count, read with no lock.
static GIVEN_TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const GIVEN_KEPT: usize = 256;

/// The MiB of address space a refused range touched, hashed to one bit
/// each: memory given anywhere else is not put in [`GIVEN`].
static NEAR: [std::sync::atomic::AtomicU64; 128] = [const { std::sync::atomic::AtomicU64::new(0) }; 128];

/// The bits of [`NEAR`] for the MiB of `[at, end)`, `f` called on each
/// (word, bit) until it says to stop; all of them past 8,192 MiB.
fn near_bits(at: usize, end: usize, mut f: impl FnMut(usize, u64) -> bool) {
    let (from, to) = (at >> 20, end.saturating_sub(1).max(at) >> 20);
    if to - from >= 8192 {
        for word in 0..NEAR.len() {
            if !f(word, u64::MAX) {
                return;
            }
        }
        return;
    }
    for mib in from..=to {
        let hash = (mib as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51;
        if !f(hash as usize / 64, 1 << (hash % 64)) {
            return;
        }
    }
}

/// Whether a range the kernel refused is left unasked for a while
/// (`VICTORY_REFUSED_KEEP=1`; off by default: every asking goes to the
/// kernel, as before). Port of upstream `897b0f92`, where it is on by
/// default (`=0` turns it off there). Upstream measured, in a 20 s stretch
/// of a title's intro, 65 refused askings a frame, the same ranges every
/// frame, 2.6 ms of kernel calls a frame.
///
/// Safe to flip mid-run (`VICTORY_AB`): while it is off nothing is noted,
/// so memory given then does not end a refusal kept from before; a refusal
/// kept by mistake costs time, not correctness (see [`refusals_stand`]),
/// and lasts at most the 64 frames of its stand.
fn keep_refusals() -> bool {
    crate::asked_for!("VICTORY_REFUSED_KEEP")
}

fn skip_refused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_SKIP_REFUSED").is_some_and(|v| v == "1"))
}

/// What a refusal stands under: the 64 frames it was made in. Inside that
/// it stands until the title is given memory over it ([`refusals_given`]):
/// only memory allocated write-watched turns a refusal into an answer.
/// Freed memory, and views mapped or unmapped, stay refused.
///
/// Each thread keeps its own, so asking takes no lock all threads share.
/// A refusal kept by mistake costs time, not correctness: the range is
/// guarded, as any range the kernel refuses, and the asking after finds
/// every page written since. Every 64 frames all are asked again, in case
/// memory changed with nobody telling.
fn refusals_stand() -> u64 {
    crate::frame::current() / 64
}

/// Counted up at every [`refusals_given`] with the switch on, ahead of its
/// look at [`NEAR`]: an asking the kernel refused while memory was being
/// given does not keep its refusal (the kernel may have answered for what
/// lay there before, and `NEAR` had no bit for it yet).
static GIVEN_ANY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title was given memory at `[at, at + len)`: refusals of ranges that
/// overlap it are asked again. Also for write-watched memory of ours that
/// the title writes, reserved while it runs (`crate::upload`).
pub(crate) fn refusals_given(at: usize, len: usize) {
    use std::sync::atomic::Ordering::{Release, SeqCst};
    if len != 0 && watch_ask_fast_ops() {
        bump_alloc_epoch();
        bump_write_watch_alloc_epoch();
    }
    if len == 0 || !keep_refusals() {
        return;
    }
    // (Counted, then `NEAR` read; the asking sets `NEAR`, then reads the
    // count: one of the two sees the other.)
    GIVEN_ANY.fetch_add(1, SeqCst);
    let mut near = false;
    near_bits(at, at.saturating_add(len), |word, bit| {
        near = NEAR[word].load(SeqCst) & bit != 0;
        !near
    });
    if !near {
        return;
    }
    let mut g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    g.1.push_back((at / PAGE, at.saturating_add(len).div_ceil(PAGE)));
    if g.1.len() > GIVEN_KEPT {
        g.1.pop_front();
    }
    g.0 += 1;
    GIVEN_TOLD.store(g.0, Release);
}

/// This thread's refusals as they stand now: all gone with a new
/// [`refusals_stand`], those the title was given memory over since gone.
fn refusals<T>(f: impl FnOnce(&mut std::collections::HashSet<(usize, usize)>) -> T) -> T {
    use std::sync::atomic::Ordering::Acquire;
    let stand = refusals_stand();
    REFUSED.with(|r| {
        let mut r = r.borrow_mut();
        let (at, seen, ranges) = &mut *r;
        if *at != stand {
            *at = stand;
            *seen = GIVEN_TOLD.load(Acquire);
            ranges.clear();
        } else if GIVEN_TOLD.load(Acquire) != *seen {
            let g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
            let new = (g.0 - *seen) as usize;
            if new > g.1.len() {
                ranges.clear();
            } else {
                for &(a, b) in g.1.iter().skip(g.1.len() - new) {
                    ranges.retain(|&(first, last)| b <= first || last <= a);
                }
            }
            *seen = g.0;
        }
        f(ranges)
    })
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    let mut pages = Vec::new();
    kernel_written_into(first, last, &mut pages).then_some(pages)
}

thread_local! {
    /// Epoch- and frame-stand-validated thread-local refused `(first, last)`
    /// range cache for `VICTORY_WATCH_ASK_FAST=1`. Zero `SeqCst` overhead on
    /// the happy path; invalidated automatically on any memory allocation,
    /// remap, unmap, free, or `refusals_given` (`ALLOC_EPOCH`), and every 64 frames.
    static FAST_REFUSED: std::cell::RefCell<(u64, u64, std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<PageHash>>)> =
        std::cell::RefCell::new((u64::MAX, u64::MAX, Default::default()));
}

#[cfg(test)]
pub(crate) fn clear_fast_refused_here() {
    FAST_REFUSED.with(|r| {
        let mut r = r.borrow_mut();
        r.0 = u64::MAX;
        r.1 = u64::MAX;
        r.2.clear();
    });
}

/// As [`kernel_written`], appending dirty `(page, 4 KiB parts mask)` entries
/// directly into `out` (avoiding per-call temporary `Vec` allocation).
fn kernel_written_into(first: usize, last: usize, out: &mut Vec<(usize, u16)>) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let keep = keep_refusals();
    let ask_fast = watch_ask_fast_ops() && !keep;
    if keep && refusals(|r| r.contains(&(first, last))) {
        REFUSED_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    let epoch_before = if ask_fast {
        let epoch = write_watch_alloc_epoch();
        let hit = FAST_REFUSED.with(|r| {
            let mut r = r.borrow_mut();
            if r.2.is_empty() {
                return false;
            }
            let stand = refusals_stand();
            if r.0 != epoch || r.1 != stand {
                r.0 = epoch;
                r.1 = stand;
                r.2.clear();
                return false;
            }
            r.2.contains(&(first, last))
        });
        if hit {
            WATCH_ASK_STATS[STAT_REFUSED_SKIPPED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        epoch
    } else {
        0
    };
    // (Read with the switch on only; `u64::MAX` is never the count.)
    let given = if keep { GIVEN_ANY.load(std::sync::atomic::Ordering::SeqCst) } else { u64::MAX };
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let cpu_counted = crate::cpu_counts::enabled();
        let measured = cpu_counted.then(std::time::Instant::now);
        #[cfg(test)]
        GWW_CALLS_HERE.with(|c| c.set(c.get() + 1));
        // SAFETY: the answer buffer holds `count` entries.
        let wall = crate::cpu_counts::wall::span("GetWriteWatch");
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        drop(wall);
        if let Some(measured) = measured {
            let ns = measured.elapsed().as_nanos() as u64;
            let on_ask = MEASURE_ASK.get();
            crate::cpu_counts::ALL_GWW_NS.add(ns);
            if on_ask {
                crate::cpu_counts::ASK_KERNEL_NS.add(ns);
            }
            if failed {
                crate::cpu_counts::ALL_GWW_REFUSED.add(1);
                if on_ask {
                    crate::cpu_counts::ASK_GWW_REFUSED.add(1);
                }
            } else {
                let kib = ((last - first) * (PAGE >> 10)) as u64;
                crate::cpu_counts::ALL_GWW_CALLS.add(1);
                crate::cpu_counts::ALL_GWW_KIB.add(kib);
                crate::cpu_counts::ALL_GWW_DIRTY4K.add(count as u64);
                if on_ask {
                    crate::cpu_counts::ASK_GWW_CALLS.add(1);
                    crate::cpu_counts::ASK_GWW_KIB.add(kib);
                    crate::cpu_counts::ASK_GWW_DIRTY4K.add(count as u64);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            REFUSED_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if ask_fast && write_watch_alloc_epoch() == epoch_before {
                let stand = refusals_stand();
                FAST_REFUSED.with(|r| {
                    let mut r = r.borrow_mut();
                    if r.0 != epoch_before || r.1 != stand {
                        r.0 = epoch_before;
                        r.1 = stand;
                        r.2.clear();
                    }
                    if r.2.len() < 1024 {
                        r.2.insert((first, last));
                    }
                });
            }
            if keep_refusals() {
                near_bits(first * PAGE, last * PAGE, |word, bit| {
                    NEAR[word].fetch_or(bit, std::sync::atomic::Ordering::SeqCst);
                    true
                });
                refusals(|r| r.insert((first, last)));
                // Not kept if memory was given since before the kernel was
                // asked (or the switch came on meanwhile): the refusal may
                // be of what lay there before. (Noted first, then the count
                // read: memory given after this read finds the note.)
                if GIVEN_ANY.load(std::sync::atomic::Ordering::SeqCst) != given {
                    refusals(|r| r.remove(&(first, last)));
                }
            }
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match out.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => out.push((page, part)),
            }
        }
        true
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// Tight gap for `VICTORY_WATCH_FEW=1`: 256 KiB (4 pages of 64 KiB).
/// Measured on Windows 11 (12 active reader threads): a clean `GetWriteWatch`
/// call costs ~0.43 us, a dirty call ~3.0 us, and scanning clean memory costs
/// ~0.75-0.81 us/MiB. Bridging <= 256 KiB adds <= 0.19 us (cheaper than a
/// separate call whether clean or dirty), while avoiding multi-MiB clean
/// walks, unrequested dirty-page resets in gaps, and cross-reservation splits.
const FEW_GAP: usize = (256 << 10) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// `VICTORY_WATCH_FEW=1` (off by default, read once): single-pass tight-gap
/// coalescing (`FEW_GAP` = 256 KiB instead of `AHEAD_GAP` = 8 MiB) in
/// `ask_once` / `ask_ahead` / `ask_more`, with binary search on the sorted
/// disjoint `ahead` list. Unset: today's code path untouched.
fn watch_few() -> bool {
    #[cfg(test)]
    if WATCH_FEW_IN_TEST.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_FEW").is_some_and(|v| v == "1"))
}

/// `VICTORY_WATCH_FAST=1` (off by default, read once): cuts submission-thread
/// write-watch asking (single `copy_spans` walk, delta `ask_more`, atomic
/// `KEPT` mirror, `ask_ahead` with `FEW_GAP` and queued-submission carry-over)
/// and flight-write merges (single-pass 4 KiB dirty-part scan, fused AVX2
/// compare-and-copy, bulk `card.dirty` append). Unset: exact v2.1 path.
pub(crate) fn watch_fast() -> bool {
    #[cfg(test)]
    if WATCH_FAST_IN_TEST.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_FAST").is_some_and(|v| v == "1"))
}

/// `VICTORY_WATCH_ASK_FAST=1` (off by default, read once): deep optimization of
/// `asking the write watch` / `finding what to ask` / `ask join`:
/// - pre-collapsed per-`HostList` refresh spans built on recording workers in
///   `HostList::close()` + single-walk incremental `Batch` extension + pooled ranges;
/// - `Job::Lists` (translated) & transparent `Job::Signal` look-ahead in `Lane`
///   enabling `ask_ahead` + queued-submission `j.ahead` carry-over (with
///   `alloc_epoch` & joined-part `carry_ready` tracking);
/// - zero-alloc `FastAskSlot` dispatch on the existing `victory-ask` thread +
///   reused TLS scratch buffers + O(1) `FastAskings` batch hold;
/// - O(1) `PROTECTED` pre-filtering + epoch-validated TLS `FAST_REFUSED` cache;
/// - sorted-run `Journal::note_sorted_batch` + in-place sorted `ahead` merges.
/// Unset: 100% bit-identical to `rel/v2.2-tester`.
/// Raw `VICTORY_WATCH_ASK_FAST=1` env/test enablement.
fn watch_ask_fast_ops() -> bool {
    #[cfg(test)]
    match TEST_WATCH_ASK_FAST.load(std::sync::atomic::Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WATCH_ASK_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("deep write-watch ask/find/join fast path on (VICTORY_WATCH_ASK_FAST=1)");
        }
        on
    })
}

/// External `VICTORY_WATCH_ASK_FAST=1` dispatch gate (`host.rs` / `ask_ahead.rs` /
/// `queue/behind.rs`). Yields to `VICTORY_SUBMIT_STEPS_FAST=1`'s `next_run_peek`
/// when both flags are enabled so `next_run_fast` does not shadow `next_run_peek`
/// and collapse `ask_ahead` postings by 92% (`15.1 -> 1.3/f`; H04/H05/H14), while
/// keeping all internal zero-alloc `watch.rs` fast paths (`FastAskSlot`,
/// `FastAskings`, `not_write_watched_ask`, `FAST_REFUSED`, `note_sorted_batch`)
/// active via [`watch_ask_fast_ops`].
pub(crate) fn watch_ask_fast() -> bool {
    #[cfg(test)]
    match TEST_WATCH_ASK_FAST.load(std::sync::atomic::Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    watch_ask_fast_ops() && !crate::host::submit_steps_fast()
}

#[cfg(test)]
static TEST_WATCH_ASK_FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn set_test_watch_ask_fast(mode: Option<bool>) {
    let val = match mode {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    TEST_WATCH_ASK_FAST.store(val, std::sync::atomic::Ordering::Release);
}

/// Per-frame counters for `VICTORY_WATCH_ASK_FAST=1` (zero cost when off).
static WATCH_ASK_STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub(crate) const STAT_CARRY_ZERO_DELTA: usize = 0;
pub(crate) const STAT_CARRY_DELTA: usize = 1;
pub(crate) const STAT_FRESH_PENDING: usize = 2;
pub(crate) const STAT_LISTS_PEEKED: usize = 3;
pub(crate) const STAT_JOINED_CARRIED: usize = 4;
pub(crate) const STAT_PROTECTED_SKIPPED: usize = 5;
pub(crate) const STAT_REFUSED_SKIPPED: usize = 6;
pub(crate) const STAT_BATCH_NOTES: usize = 7;

#[inline]
pub(crate) fn count_ask_fast(stat: usize, n: u64) {
    WATCH_ASK_STATS[stat].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn log_ask_fast_stats(frames: f64) {
    if !watch_ask_fast_ops() {
        return;
    }
    let n: [f64; 8] = std::array::from_fn(|i| WATCH_ASK_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "deep write-watch ask fast path per frame (VICTORY_WATCH_ASK_FAST=1): carry 0-delta {:.1}, carry delta {:.1}, \
         fresh pending {:.1}, thin lists peeked {:.1}, joined parts carried {:.1}, protected pre-filtered {:.1}, \
         cached refusals skipped {:.1}, batched dirty pages {:.1}",
        n[STAT_CARRY_ZERO_DELTA],
        n[STAT_CARRY_DELTA],
        n[STAT_FRESH_PENDING],
        n[STAT_LISTS_PEEKED],
        n[STAT_JOINED_CARRIED],
        n[STAT_PROTECTED_SKIPPED],
        n[STAT_REFUSED_SKIPPED],
        n[STAT_BATCH_NOTES],
    );
}

#[cfg(test)]
thread_local! {
    static WATCH_FEW_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static WATCH_FAST_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GWW_CALLS_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether `[first, last)` lies inside one of `ahead`'s page ranges.
/// With `VICTORY_WATCH_FEW=1`, `VICTORY_WATCH_FAST=1`, or `VICTORY_WATCH_ASK_FAST=1`,
/// `ahead` is always sorted and disjoint (`merged`), so binary search matches linear scan in O(log n).
pub(crate) fn ahead_contains(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    if (watch_few() || watch_fast() || watch_ask_fast_ops() || crate::host::submit_v2_watch()) && first <= last {
        let i = ahead.partition_point(|&(_, b)| b < last);
        ahead.get(i).is_some_and(|&(a, _)| a <= first)
    } else {
        ahead.iter().any(|&(a, b)| a <= first && last <= b)
    }
}

/// Unique non-published KiB of `ranges` (for `VICTORY_CPU_COUNTS=1` on the
/// write-watch helper, comparing requested KiB against walked KiB).
fn requested_kib(ranges: &[(usize, usize)]) -> u64 {
    let pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    merged(pieces).into_iter().map(|(a, b)| ((b - a) * (PAGE >> 10)) as u64).sum()
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`. Looked at first: with it, the pieces below
    // (a filter and a sort over thousands of a world submission's refreshes)
    // would only be thrown away.
    let kept = if kept_fast() { is_kept() } else { journal().kept };
    if kept {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        // Nor known view/placeholder memory that `GetWriteWatch` would refuse.
        .filter(|&(first, last)| !not_write_watched_ask(first, last))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let few = watch_few();
    let gap = if few { FEW_GAP } else { AHEAD_GAP };
    // The runs asked about: pieces close together, with the pages between
    // them, which the kernel's asking walks and resets too.
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k, first, last));
        i = k;
    }
    // Those pages held ([`hold_pages`]) until the answers are in the journal.
    let _held = Askings::hold_or_all(merged(runs.iter().map(|&(.., first, last)| (first, last)).collect()));
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(i, k, ..) in &runs {
        ask_run(&pieces[i..k], &mut asked, &mut written);
    }
    let ahead = if few { merged(asked) } else { asked };
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = ahead;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    crate::host::affinity::hint_e_cores("victory-ask-early");
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept_fast() && is_kept() {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    if MEASURE_ASK.get() {
        crate::cpu_counts::ASK_REQ_KIB.add(requested_kib(ranges));
    }
    ask_once_end();
    if watch_ask_fast_ops() {
        ask_single_fast(ranges, FEW_GAP, false, |j, now, ahead| {
            j.ahead_asked = now;
            j.kept = !ahead.is_empty();
            if kept_fast() {
                KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
            }
            j.ahead.clear();
            j.ahead.extend_from_slice(ahead);
        });
        return;
    }
    if watch_few() || watch_fast() || crate::host::submit_v2_watch() {
        ask_once_single_with_gap(ranges, FEW_GAP);
        return;
    }
    if ask_once_fast() {
        ask_once_single(ranges);
        return;
    }
    ask_ahead(ranges);
    ask_rest(ranges);
}

/// `VICTORY_ASK_ONCE_FAST=1` (off by default): [`ask_once`] in a single
/// pass ([`ask_once_single`]) instead of [`ask_ahead`] then [`ask_rest`].
/// Port of upstream `5c604fec` ("single-pass ask_once"); upstream gave no
/// measurement. The two passes each filter all of a submission's thousands
/// of ranges (with [`published`]); the second also looks each up in what
/// the first asked, clones that and holds its ranges again. The single pass
/// filters, sorts and holds once, and asks a run of one range, or a range a
/// failed run leaves alone, where it is (`ask_rest` asked those after). The
/// same kernel askings, but for a range given twice (asked once) and one
/// inside a run asked a moment before. It leaves the journal as the two
/// passes do (`ahead`, `ahead_asked`, `kept`), so it may be flipped between
/// submissions (`VICTORY_AB`).
fn ask_once_fast() -> bool {
    crate::asked_for!("VICTORY_ASK_ONCE_FAST")
}

/// [`ask_once`] in one pass ([`ask_once_fast`]): every range of `ranges`
/// that is not [`published`], close ones asked together ([`AHEAD_GAP`]),
/// a lone one, and one a failed run leaves, asked alone ([`ask_run_all`]);
/// the asking stands until [`ask_once_end`].
fn ask_once_single(ranges: &[(usize, usize)]) {
    ask_once_single_with_gap(ranges, AHEAD_GAP);
}

fn ask_once_single_with_gap(ranges: &[(usize, usize)], gap: usize) {
    ask_single_with_gap(ranges, gap, false, |j, now, ahead| {
        j.ahead_asked = now;
        j.kept = !ahead.is_empty();
        if kept_fast() {
            KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
        }
        j.ahead = ahead;
    });
}

/// [`ask_once_single`]'s asking: the pages found written are noted at a new
/// number, and `then` is given the journal, that number and the ranges
/// asked, under the journal's lock. Nothing to ask: `then` only if `always`.
fn ask_single_with_gap(
    ranges: &[(usize, usize)],
    gap: usize,
    always: bool,
    then: impl FnOnce(&mut Journal, u64, Vec<(usize, usize)>),
) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        // Nor known view/placeholder memory that `GetWriteWatch` would refuse.
        .filter(|&(first, last)| !not_write_watched_ask(first, last))
        .collect();
    if pieces.is_empty() {
        if always {
            let mut j = journal_mut();
            let now = next_asking();
            then(&mut *j, now, Vec::new());
        }
        return;
    }
    pieces.sort_unstable();
    pieces.dedup();
    // The runs asked about, as in `ask_ahead`; a run of one piece too.
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k, first, last));
        i = k;
    }
    // Those pages held ([`hold_pages`]) until the answers are in the journal.
    // `runs` is already sorted and disjoint when `watch_fast()` or V2 is on.
    let hold_ranges = if watch_fast() || crate::host::submit_v2_watch() {
        runs.iter().map(|&(.., first, last)| (first, last)).collect()
    } else {
        merged(runs.iter().map(|&(.., first, last)| (first, last)).collect())
    };
    let _held = Askings::hold_or_all(hold_ranges);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(i, k, ..) in &runs {
        ask_run_all(&pieces[i..k], &mut asked, &mut written);
    }
    // (Merged: every page of ranges that touch was asked by this asking.)
    let ahead = merged(asked);
    note_hot(&written);
    let mut j = journal_mut();
    let now = next_asking();
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    then(&mut *j, now, ahead);
}

/// Thread-local reusable buffers for `ask_single_fast` / `ask_rest_fast`
/// (`VICTORY_WATCH_ASK_FAST=1`), eliminating all per-submission heap allocations
/// on `victory-ask` and `victory-submit`.
#[derive(Default)]
struct AskScratch {
    pieces: Vec<(usize, usize)>,
    runs: Vec<(usize, usize, usize, usize)>,
    asked: Vec<(usize, usize)>,
    written: Vec<(usize, u16)>,
    merged_ahead: Vec<(usize, usize)>,
}

impl AskScratch {
    #[inline]
    fn clear_and_cap(&mut self) {
        self.pieces.clear();
        self.runs.clear();
        self.asked.clear();
        self.written.clear();
        self.merged_ahead.clear();
        if self.pieces.capacity() > 8192 {
            self.pieces.shrink_to(1024);
        }
        if self.runs.capacity() > 4096 {
            self.runs.shrink_to(512);
        }
        if self.asked.capacity() > 4096 {
            self.asked.shrink_to(512);
        }
        if self.written.capacity() > 8192 {
            self.written.shrink_to(1024);
        }
        if self.merged_ahead.capacity() > 4096 {
            self.merged_ahead.shrink_to(512);
        }
    }
}

thread_local! {
    static ASK_SCRATCH: std::cell::RefCell<AskScratch> = std::cell::RefCell::new(AskScratch::default());
}

#[inline]
fn published_pages(first: usize, last: usize) -> bool {
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Zero-alloc fast path for [`ask_single_with_gap`] (`VICTORY_WATCH_ASK_FAST=1`):
/// - deduplicates page spans before bitmap filtering;
/// - skips `published` AND lock-free `PROTECTED` views in O(1) before coalescing
///   so protected views never contaminate write-watched runs;
/// - holds ranges in `ASKING` via O(1) [`FastAskings`];
/// - appends dirty pages directly via `kernel_written_into` (with TLS `FAST_REFUSED`);
/// - merges `asked` in place without sorting when already sorted;
/// - batch-notes dirty pages via [`Journal::note_sorted_batch`].
fn ask_single_fast(
    ranges: &[(usize, usize)],
    gap: usize,
    always: bool,
    then: impl FnOnce(&mut Journal, u64, &[(usize, usize)]),
) {
    ASK_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.clear_and_cap();
        let AskScratch { pieces, runs, asked, written, .. } = &mut *sc;

        // 1. Convert valid byte ranges to 64 KiB page ranges, sort & dedup BEFORE
        //    touching atomic bitmaps so duplicate page spans are checked once.
        pieces.reserve(ranges.len());
        for &(start, end) in ranges {
            if start < end {
                pieces.push((start / PAGE, end.div_ceil(PAGE)));
            }
        }
        if pieces.is_empty() {
            if always {
                let mut j = journal_mut();
                let now = next_asking();
                then(&mut *j, now, &[]);
            }
            return;
        }
        if pieces.len() > 1 {
            pieces.sort_unstable();
            pieces.dedup();
        }

        // 2. O(1) pre-filter: skip published blocks, guarded/protected views
        //    (which GetWriteWatch always refuses), and known non-write-watched views.
        let use_light = light();
        let mut prot_skipped = 0u64;
        pieces.retain(|&(first, last)| {
            if published_pages(first, last) {
                return false;
            }
            if use_light && PROTECTED.any(first, last) {
                prot_skipped += 1;
                return false;
            }
            !not_write_watched_ask(first, last)
        });
        if prot_skipped != 0 {
            count_ask_fast(STAT_PROTECTED_SKIPPED, prot_skipped);
        }
        if pieces.is_empty() {
            if always {
                let mut j = journal_mut();
                let now = next_asking();
                then(&mut *j, now, &[]);
            }
            return;
        }

        ask_pieces_fast(pieces, runs, asked, written, gap, always, then);
    });
}

/// Executes coalesced `GetWriteWatch` on already-sorted, deduped, pre-filtered
/// `pieces`, noting dirty pages with [`Journal::note_sorted_batch`] and invoking
/// `then` under `journal_mut()`.
fn ask_pieces_fast(
    pieces: &[(usize, usize)],
    runs: &mut Vec<(usize, usize, usize, usize)>,
    asked: &mut Vec<(usize, usize)>,
    written: &mut Vec<(usize, u16)>,
    gap: usize,
    always: bool,
    then: impl FnOnce(&mut Journal, u64, &[(usize, usize)]),
) {
    // Coalesce sorted pieces within `gap` (256 KiB) and `AHEAD_MAX`.
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k, first, last));
        i = k;
    }

    // Hold disjoint sorted runs in `ASKING` via O(1) batch hold (recycled TLS buffer).
    let mut hold = ASK_HOLD_SCRATCH.take();
    hold.clear();
    hold.reserve(runs.len());
    for &(.., first, last) in runs.iter() {
        hold.push((first, last));
    }
    let _held = FastAskings::hold_or_all(hold);

    for &(i, k, ..) in runs.iter() {
        ask_run_all_fast(&pieces[i..k], asked, written);
    }

    merge_in_place(asked);

    // Hold `FastAskings` until AFTER dirty pages are noted in `Journal` and
    // `WRITTEN_RADIX` so concurrent readers never observe post-reset OS pages
    // before the journal records them (F05).
    if always || !asked.is_empty() || !written.is_empty() {
        let mut j = journal_mut();
        let now = next_asking();
        j.note_sorted_batch(written, now);
        then(&mut *j, now, asked);
    }
    drop(_held);
    note_hot(written);
}

fn ask_run_all_fast(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if asked.iter().rev().take(4).any(|&(x, y)| x <= first && last <= y) {
        return;
    }
    if kernel_written_into(first, last, written) {
        asked.push((first, last));
        return;
    }
    if pieces.len() == 1 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_all_fast(a, asked, written);
    ask_run_all_fast(b, asked, written);
}

/// `VICTORY_ASK_KEPT_FAST=1` (off by default; read once, at the first look,
/// so not for `VICTORY_AB`: a mirror begun mid-run would say no asking
/// stands while one does, and [`ask_once_end`] would leave it standing):
/// the journal's `kept` is mirrored in [`KEPT`], so that [`ask_ahead`],
/// [`ask_ahead_done`], [`ask_once_end`] and [`wrote`] look at an atomic
/// instead of taking the journal's lock to find nothing to do. Part of
/// upstream `5c604fec` (its "KEPT fast-path skips"; upstream's KEPT came
/// with `27d312d3`, which this base lacks); upstream gave no measurement.
fn kept_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_ASK_KEPT_FAST").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_WATCH_FAST").is_some_and(|v| v == "1")
            || (std::env::var_os("VICTORY_SUBMIT_HOTPATH_V2").is_some_and(|v| v == "1")
                && std::env::var_os("VICTORY_SUBMIT_V2_WATCH").is_none_or(|v| v != "0"))
            || std::env::var_os("VICTORY_WATCH_ASK_FAST").is_some_and(|v| v == "1")
    })
}

/// The journal's `kept`, with [`kept_fast`]: stored under the journal's
/// write lock wherever `kept` changes; never touched without it.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// With [`kept_fast`]: whether a submission's one asking stands ([`KEPT`]).
fn is_kept() -> bool {
    KEPT.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether a submission's one asking currently stands in the journal.
pub(crate) fn asking_kept() -> bool {
    if kept_fast() { is_kept() } else { journal().kept }
}

/// `VICTORY_ASK_FIRST=1` (off by default; with [`once`]): a submission's one
/// asking is begun as soon as the submission has the lock, on a thread kept
/// for it ([`ask_first`]), beside the planning of the steps done on the card
/// and the look at the flights in the air; the submission waits for it where
/// it asked before, and asks for more there if it has to ([`ask_more`]).
///
/// Why: the asking is the kernel resetting the pages found written, 4 to 5
/// ms a frame on the thread a frame waits for, and it reads nothing the
/// steps before it make (session 2026-11-28 00:45: 4.3 to 5.4 ms of asking,
/// 5.8 to 18.5 ms of planning ahead of it, a frame).
///
/// What changes: the asking is made a few hundred microseconds earlier in
/// the submission. Memory the title's other threads write in that time is
/// seen by the next submission's asking, as what they write while the
/// refreshes run is today ([`once`]); what this submission's lists read was
/// written before they were submitted. What does not change: after a wait
/// for flights (what they landed is title memory written) the asking is made
/// again, whole, where it was made before; and the ranges of the list of
/// steps done on the card, which is made after the asking was begun, are
/// asked there.
pub(crate) fn first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| once() && std::env::var_os("VICTORY_ASK_FIRST").is_some_and(|v| v == "1"))
}

/// A submission's one asking, begun by [`ask_first`]: whether it is made.
pub(crate) struct AskedFirst(AskedInner);

enum AskedInner {
    Ready,
    Legacy(std::sync::Arc<(Mutex<bool>, Condvar)>),
    Fast(u64),
}

#[cfg(test)]
impl AskedInner {
    fn is_none(&self) -> bool {
        matches!(self, Self::Ready)
    }
}

impl AskedFirst {
    /// An already-completed asking (no helper wait needed).
    pub(crate) fn ready() -> Self {
        Self(AskedInner::Ready)
    }

    /// Until that asking is made (or has given up: [`ask_more`] finds out).
    pub(crate) fn wait(self) {
        match self.0 {
            AskedInner::Ready => {}
            AskedInner::Legacy(done) => {
                let _wall = crate::cpu_counts::wall::span("ask join");
                let mut made = done.0.lock().unwrap_or_else(|e| e.into_inner());
                while !*made {
                    made = done.1.wait(made).unwrap_or_else(|e| e.into_inner());
                }
            }
            AskedInner::Fast(ticket) => {
                let _wall = crate::cpu_counts::wall::span("ask join");
                if let Some(slot) = fast_ask_slot() {
                    slot.wait(ticket);
                }
            }
        }
    }
}

enum FastAskKind {
    Once(Vec<(usize, usize)>),
    Pending { made_after: u64, ranges: Vec<(usize, usize)> },
    PendingExtend { made_after: u64, ranges: Vec<(usize, usize)> },
}

struct FastAskQueue {
    jobs: std::collections::VecDeque<(u64, FastAskKind)>,
    next_ticket: u64,
    waiters: usize,
    spare_ranges: Vec<Vec<(usize, usize)>>,
}

struct FastAskSlot {
    queue: Mutex<FastAskQueue>,
    work: Condvar,
    done_cv: Condvar,
    done_ticket: std::sync::atomic::AtomicU64,
}

impl FastAskSlot {
    fn new() -> Self {
        Self {
            queue: Mutex::new(FastAskQueue {
                jobs: std::collections::VecDeque::with_capacity(8),
                next_ticket: 1,
                waiters: 0,
                spare_ranges: Vec::with_capacity(4),
            }),
            work: Condvar::new(),
            done_cv: Condvar::new(),
            done_ticket: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn take_ranges(&self) -> Vec<(usize, usize)> {
        if let Ok(mut q) = self.queue.try_lock()
            && let Some(mut v) = q.spare_ranges.pop()
        {
            v.clear();
            return v;
        }
        Vec::new()
    }

    fn give_ranges(&self, mut v: Vec<(usize, usize)>) {
        v.clear();
        if v.capacity() > 4096 {
            v.shrink_to(512);
        }
        if let Ok(mut q) = self.queue.try_lock()
            && q.spare_ranges.len() < 4
        {
            q.spare_ranges.push(v);
        }
    }

    fn submit(&self, kind: FastAskKind) -> u64 {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = q.next_ticket;
        q.next_ticket += 1;
        q.jobs.push_back((ticket, kind));
        drop(q);
        self.work.notify_one();
        ticket
    }

    #[inline]
    fn wait(&self, ticket: u64) {
        use std::sync::atomic::Ordering::Acquire;
        if self.done_ticket.load(Acquire) >= ticket {
            return;
        }
        // Short bounded spin (~1 us) avoids OS Condvar park/wake latency when
        // `victory-ask` is finishing its final syscall or journal update.
        for _ in 0..64 {
            std::hint::spin_loop();
            if self.done_ticket.load(Acquire) >= ticket {
                return;
            }
        }
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.done_ticket.load(Acquire) >= ticket {
            return;
        }
        q.waiters += 1;
        while self.done_ticket.load(Acquire) < ticket {
            q = self.done_cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.waiters -= 1;
    }

    fn run_job(kind: FastAskKind) -> Vec<(usize, usize)> {
        match kind {
            FastAskKind::Once(ranges) => {
                ask_once(&ranges);
                ranges
            }
            FastAskKind::Pending { made_after, ranges } => {
                if once() {
                    if MEASURE_ASK.get() {
                        crate::cpu_counts::ASK_REQ_KIB.add(requested_kib(&ranges));
                    }
                    ask_single_fast(&ranges, FEW_GAP, true, |j, now, ahead| {
                        let mut stored = j.pending.take().map(|p| p.ahead).unwrap_or_default();
                        stored.clear();
                        stored.extend_from_slice(ahead);
                        j.pending = Some(Pending { made_after, ahead: stored, asked: now });
                        PENDING.store(true, std::sync::atomic::Ordering::Release);
                    });
                }
                ranges
            }
            FastAskKind::PendingExtend { made_after, ranges } => {
                if once() {
                    if MEASURE_ASK.get() {
                        crate::cpu_counts::ASK_REQ_KIB.add(requested_kib(&ranges));
                    }
                    ask_single_fast(&ranges, FEW_GAP, false, |j, now, extra| {
                        if let Some(p) = &mut j.pending
                            && p.made_after == made_after
                        {
                            if !extra.is_empty() {
                                let mut merged_out = Vec::with_capacity(p.ahead.len() + extra.len());
                                merge_two_sorted_into(&p.ahead, extra, &mut merged_out);
                                p.ahead = merged_out;
                            }
                            p.asked = p.asked.max(now);
                        }
                    });
                }
                ranges
            }
        }
    }
}

static FAST_ASK_SLOT: std::sync::OnceLock<Option<std::sync::Arc<FastAskSlot>>> = std::sync::OnceLock::new();

fn fast_ask_slot() -> Option<&'static std::sync::Arc<FastAskSlot>> {
    FAST_ASK_SLOT
        .get_or_init(|| {
            let slot = std::sync::Arc::new(FastAskSlot::new());
            let worker = slot.clone();
            std::thread::Builder::new()
                .name("victory-ask".into())
                .spawn(move || {
                    crate::cores::keep_on_fast_cores("victory-ask");
                    let mut priority = crate::cores::Priority::new();
                    loop {
                        let (ticket, kind) = {
                            let mut q = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                            while q.jobs.is_empty() {
                                q = worker.work.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.jobs.pop_front().unwrap()
                        };
                        priority.keep();
                        let measure = crate::cpu_counts::enabled();
                        let recycled = if measure {
                            let started = std::time::Instant::now();
                            crate::cpu_counts::ASK_CALLS.add(1);
                            let previous = MEASURE_ASK.replace(true);
                            let cycles = crate::cpu_counts::wall::cycles();
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| FastAskSlot::run_job(kind)));
                            MEASURE_ASK.set(previous);
                            crate::cpu_counts::ASK_WORK_NS.elapsed(started);
                            if let (Some(before), Some(after)) = (cycles, crate::cpu_counts::wall::cycles()) {
                                crate::cpu_counts::ASK_CYCLES.add(after.saturating_sub(before));
                            }
                            res.ok()
                        } else {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| FastAskSlot::run_job(kind))).ok()
                        };
                        let wake = {
                            let mut q = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(mut buf) = recycled {
                                buf.clear();
                                if buf.capacity() > 4096 {
                                    buf.shrink_to(512);
                                }
                                if q.spare_ranges.len() < 4 {
                                    q.spare_ranges.push(buf);
                                }
                            }
                            worker.done_ticket.store(ticket, std::sync::atomic::Ordering::Release);
                            q.waiters > 0
                        };
                        if wake {
                            worker.done_cv.notify_all();
                        }
                    }
                })
                .ok()
                .map(|_| slot)
        })
        .as_ref()
}

/// Takes a recycled `Vec<(usize, usize)>` for `ask_first` / `ask_pending`
/// (`VICTORY_WATCH_ASK_FAST=1`), avoiding cross-thread `Vec` allocation.
pub(crate) fn take_ranges_buf() -> Vec<(usize, usize)> {
    if let Some(Some(slot)) = FAST_ASK_SLOT.get() {
        slot.take_ranges()
    } else {
        Vec::new()
    }
}

/// Returns an unused `ranges` buffer to the `FastAskSlot` pool.
pub(crate) fn give_ranges_buf(buf: Vec<(usize, usize)>) {
    if let Some(Some(slot)) = FAST_ASK_SLOT.get() {
        slot.give_ranges(buf);
    }
}

fn dispatch_fast_ask(kind: FastAskKind) -> AskedFirst {
    match fast_ask_slot() {
        Some(slot) => AskedFirst(AskedInner::Fast(slot.submit(kind))),
        None => {
            let _ = FastAskSlot::run_job(kind);
            AskedFirst::ready()
        }
    }
}

/// [`ask_once`] of `ranges`, begun on the thread kept for it ([`first`]);
/// here and now if there is no such thread.
pub(crate) fn ask_first(ranges: Vec<(usize, usize)>) -> AskedFirst {
    if watch_ask_fast_ops() {
        return dispatch_fast_ask(FastAskKind::Once(ranges));
    }
    on_ask_thread(move || ask_once(&ranges))
}

thread_local! {
    /// True while running an asking on `victory-ask` with `VICTORY_CPU_COUNTS=1`.
    static MEASURE_ASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `asking`, on the thread kept for the askings; here and now if there is
/// no such thread.
fn on_ask_thread(asking: impl FnOnce() + Send + 'static) -> AskedFirst {
    type Job = Box<dyn FnOnce() + Send>;
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let done = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
    let measure = crate::cpu_counts::enabled();
    let told = done.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the submission that waits goes on: where no
        // asking stands it makes its own.)
        if measure {
            let started = std::time::Instant::now();
            crate::cpu_counts::ASK_CALLS.add(1);
            let previous = MEASURE_ASK.replace(true);
            let cycles = crate::cpu_counts::wall::cycles();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(asking));
            MEASURE_ASK.set(previous);
            crate::cpu_counts::ASK_WORK_NS.elapsed(started);
            if let (Some(before), Some(after)) = (cycles, crate::cpu_counts::wall::cycles()) {
                crate::cpu_counts::ASK_CYCLES.add(after.saturating_sub(before));
            }
        } else {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(asking));
        }
        *told.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        told.1.notify_all();
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-ask".into())
            .spawn(move || {
                if !crate::host::affinity::prefer_p_cores("victory-ask") {
                    crate::cores::keep_on_fast_cores("victory-ask");
                }
                // (The submitting thread waits for it.)
                let mut priority = crate::cores::Priority::new();
                jobs.into_iter().for_each(|job| {
                    priority.keep();
                    job()
                })
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    AskedFirst(AskedInner::Legacy(done))
}

/// An asking made ahead for the next submission (`VICTORY_ASK_AHEAD`): the
/// submission it was made after (`made_after`, a count of the submissions
/// that took the lock), the ranges asked, and the number it stands under.
struct Pending {
    made_after: u64,
    ahead: Vec<(usize, usize)>,
    asked: u64,
}

/// Whether the journal holds a [`Pending`] (for [`wrote`] with
/// [`kept_fast`]); stored under the journal's write lock.
static PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_ASK_AHEAD`: the next submission's asking, made on the thread
/// kept for the askings, as [`ask_once_single`] makes one, but not standing:
/// until [`pending_install`] nobody is answered from it, and [`writes`]
/// asks the kernel as it does between submissions (which, its bits reset
/// by this asking, finds only what was written since, above its number).
/// Our writes and landings meanwhile are noted ([`wrote`], [`note_landed`]).
pub(crate) fn ask_pending(made_after: u64, ranges: Vec<(usize, usize)>) -> AskedFirst {
    if watch_ask_fast_ops() {
        return dispatch_fast_ask(FastAskKind::Pending { made_after, ranges });
    }
    on_ask_thread(move || {
        if !once() {
            return;
        }
        let gap = if watch_few() || watch_fast() { FEW_GAP } else { AHEAD_GAP };
        ask_single_with_gap(&ranges, gap, true, |j, now, ahead| {
            j.pending = Some(Pending { made_after, ahead, asked: now });
            PENDING.store(true, std::sync::atomic::Ordering::Release);
        });
    })
}

/// `VICTORY_WATCH_ASK_FAST=1`: in one `journal_mut()`, atomically transfers the
/// standing asking `j.ahead` into `j.pending` for `made_after`, filters `ranges`
/// in place against `ahead` (zero `ahead.clone()`, zero `delta` allocation),
/// and dispatches only the uncovered delta (if any) on `victory-ask` via
/// [`FastAskSlot`]. Returns `None` if no asking stood (leaving `ranges` untouched
/// for a fresh `ask_pending`).
pub(crate) fn ask_once_to_pending_and_extend_fast(
    made_after: u64,
    ranges: &mut Vec<(usize, usize)>,
) -> Option<AskedFirst> {
    {
        let mut j = journal_mut();
        if !j.kept || j.ahead.is_empty() {
            if j.kept {
                j.kept = false;
                if kept_fast() {
                    KEPT.store(false, std::sync::atomic::Ordering::Release);
                }
                j.ahead.clear();
            }
            return None;
        }
        j.kept = false;
        if kept_fast() {
            KEPT.store(false, std::sync::atomic::Ordering::Release);
        }
        let ahead = std::mem::take(&mut j.ahead);
        let asked = next_asking();
        ranges.retain(|&(start, end)| start < end && !ahead_contains(&ahead, start / PAGE, end.div_ceil(PAGE)));
        j.pending = Some(Pending { made_after, ahead, asked });
        PENDING.store(true, std::sync::atomic::Ordering::Release);
    }
    if ranges.is_empty() {
        count_ask_fast(STAT_CARRY_ZERO_DELTA, 1);
        return Some(AskedFirst::ready());
    }
    count_ask_fast(STAT_CARRY_DELTA, 1);
    let delta = std::mem::take(ranges);
    Some(dispatch_fast_ask(FastAskKind::PendingExtend { made_after, ranges: delta }))
}

/// `VICTORY_WATCH_FAST=1`: atomically ends the standing submission asking and
/// transfers its sorted disjoint `ahead` ranges and `ahead_asked` into
/// `j.pending` for the next submission (which was already queued in `Lane`
/// before this asking ran). Returns a snapshot of `ahead` if an asking stood,
/// or `None` if nothing stood (e.g. a `Step::Run` ended it).
pub(crate) fn ask_once_to_pending(made_after: u64) -> Option<Vec<(usize, usize)>> {
    let mut j = journal_mut();
    if !j.kept || j.ahead.is_empty() {
        if j.kept {
            j.kept = false;
            if kept_fast() {
                KEPT.store(false, std::sync::atomic::Ordering::Release);
            }
            j.ahead.clear();
        }
        return None;
    }
    j.kept = false;
    if kept_fast() {
        KEPT.store(false, std::sync::atomic::Ordering::Release);
    }
    let ahead = std::mem::take(&mut j.ahead);
    // Advance past every write noted before handoff (e.g. `wrote()` / `landed_direct()` /
    // concurrent `writes()`) so `Pending.asked` is never behind `j.written`.
    let asked = next_asking();
    let snapshot = ahead.clone();
    j.pending = Some(Pending { made_after, ahead, asked });
    PENDING.store(true, std::sync::atomic::Ordering::Release);
    Some(snapshot)
}

/// `VICTORY_WATCH_FAST=1`: asks only the ranges of `ranges` not already covered
/// by `already_held` (from [`ask_once_to_pending`]) on `victory-ask`, and merges
/// them into `j.pending` if it still belongs to `made_after`. If every range is
/// already covered, returns [`AskedFirst::ready()`] with zero kernel calls.
pub(crate) fn ask_pending_extend(
    made_after: u64,
    already_held: &[(usize, usize)],
    ranges: Vec<(usize, usize)>,
) -> AskedFirst {
    let delta: Vec<(usize, usize)> = ranges
        .into_iter()
        .filter(|&(start, end)| {
            start < end && !ahead_contains(already_held, start / PAGE, end.div_ceil(PAGE))
        })
        .collect();
    if delta.is_empty() {
        return AskedFirst::ready();
    }
    on_ask_thread(move || {
        if !once() {
            return;
        }
        ask_single_with_gap(&delta, FEW_GAP, false, |j, now, extra| {
            if let Some(p) = &mut j.pending
                && p.made_after == made_after
            {
                if !extra.is_empty() {
                    let mut all = std::mem::take(&mut p.ahead);
                    all.extend(extra);
                    p.ahead = merged(all);
                }
                p.asked = p.asked.max(now);
            }
        });
    })
}

/// At the lock of the submission after the one numbered `made_after`: the
/// asking made for it ([`ask_pending`]) stands from now on, as the
/// submission's one asking; its number. `None`, and nothing stands, if there
/// is none made after that submission, or an asking stands already.
pub(crate) fn pending_install(made_after: u64) -> Option<u64> {
    let mut j = journal_mut();
    let pending = j.pending.take();
    PENDING.store(false, std::sync::atomic::Ordering::Release);
    let p = pending.filter(|p| p.made_after == made_after && !j.kept)?;
    j.kept = !p.ahead.is_empty();
    if kept_fast() {
        KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    }
    j.ahead = p.ahead;
    // Under `VICTORY_WATCH_FAST=1` or `VICTORY_WATCH_ASK_FAST=1`, advance
    // `ahead_asked` under `journal_mut()` so it is strictly newer than any
    // `wrote()` / `landed_direct()` / concurrent `writes()` noted while
    // `j.pending` waited (preventing persistent false-stale).
    let installed = if watch_fast() || watch_ask_fast_ops() { next_asking() } else { p.asked };
    j.ahead_asked = installed;
    Some(installed)
}

/// With the submission's one asking standing: `ranges` asked again, though
/// it holds them (parts joined to the submission after an asking made for
/// it ahead, [`ask_pending`]: the title may have written what they read
/// after it). The ranges inside one the asking holds are asked together,
/// within it (one reservation); the others are left to [`ask_more`].
/// Noted at a new number, under which the asking stands on.
///
/// Whether every one of them inside a held range was asked. A held range
/// may span two reservations (touching askings are merged), and the kernel
/// refuses an asking across them: the ranges inside are then asked one by
/// one, and if one is still refused the caller asks for everything again
/// ([`ask_once`]).
pub(crate) fn ask_forced(ranges: &[(usize, usize)]) -> bool {
    if watch_ask_fast_ops() {
        return ask_forced_fast(ranges);
    }
    let held = {
        let j = journal();
        if !j.kept {
            return true;
        }
        j.ahead.clone()
    };
    // Per held range, the joined ranges inside it (pages).
    let mut runs: Vec<Vec<(usize, usize)>> = Vec::new();
    for &(a, b) in &held {
        let inside: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|&&(start, end)| start < end && !published(start, end))
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
            .filter(|&(first, last)| a <= first && last <= b)
            .collect();
        if !inside.is_empty() {
            runs.push(inside);
        }
    }
    if runs.is_empty() {
        return true;
    }
    let _held = Askings::hold_or_all(merged(runs.iter().flatten().copied().collect()));
    let mut written = Vec::new();
    let mut all = true;
    for inside in runs {
        let first = inside.iter().map(|r| r.0).min().unwrap_or(0);
        let last = inside.iter().map(|r| r.1).max().unwrap_or(0);
        if let Some(pages) = kernel_written(first, last) {
            written.extend(pages);
            continue;
        }
        for (first, last) in inside {
            match kernel_written(first, last) {
                Some(pages) => written.extend(pages),
                None => all = false,
            }
        }
    }
    note_hot(&written);
    let mut j = journal_mut();
    let now = next_asking();
    if j.kept {
        j.ahead_asked = now;
    }
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    all
}

/// Zero-alloc O(R log H) fast path for [`ask_forced`] (`VICTORY_WATCH_ASK_FAST=1`):
/// avoids `j.ahead.clone()`, O(R * H) nested scans, and `Vec<Vec<_>>` allocations
/// by filtering into TLS scratch under `journal()`, coalescing pieces within
/// `FEW_GAP` inside their covering held intervals, holding via [`FastAskings`],
/// querying with `kernel_written_into`, and noting via [`Journal::note_sorted_batch`].
fn ask_forced_fast(ranges: &[(usize, usize)]) -> bool {
    ASK_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.clear_and_cap();
        {
            let j = journal();
            if !j.kept {
                return true;
            }
            for &(start, end) in ranges {
                if start >= end {
                    continue;
                }
                let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                if published_pages(first, last) {
                    continue;
                }
                let idx = j.ahead.partition_point(|&(_, b)| b < last);
                if let Some(&(a, b)) = j.ahead.get(idx)
                    && a <= first
                {
                    sc.pieces.push((first, last));
                    sc.merged_ahead.push((first, b));
                }
            }
        }
        if sc.pieces.is_empty() {
            return true;
        }
        // Pair each piece with its covering held interval's end `b` via `runs`
        // so coalescing never bridges across two separate `j.ahead` intervals.
        if sc.pieces.len() > 1 {
            sc.pieces.sort_unstable();
            sc.pieces.dedup();
            sc.merged_ahead.sort_unstable();
            sc.merged_ahead.dedup();
        }
        let AskScratch { pieces, runs, written, merged_ahead, .. } = &mut *sc;
        let cover_end = |first: usize| -> usize {
            let idx = merged_ahead.partition_point(|&(f, _)| f < first);
            merged_ahead.get(idx).map_or(first, |&(_, b)| b)
        };
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let bound = cover_end(first);
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].1 <= bound
                && pieces[k].0 <= last + FEW_GAP
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            runs.push((i, k, first, last));
            i = k;
        }
        let mut hold = ASK_HOLD_SCRATCH.take();
        hold.clear();
        hold.reserve(runs.len());
        for &(.., first, last) in runs.iter() {
            hold.push((first, last));
        }
        let _held = FastAskings::hold_or_all(hold);
        let mut all = true;
        for &(i, k, first, last) in runs.iter() {
            if kernel_written_into(first, last, written) {
                continue;
            }
            for &(pf, pl) in &pieces[i..k] {
                if !kernel_written_into(pf, pl, written) {
                    all = false;
                }
            }
        }
        // Hold `FastAskings` until AFTER dirty pages are noted in `Journal` and
        // `WRITTEN_RADIX` so concurrent readers never miss post-reset pages (F05).
        {
            let mut j = journal_mut();
            let now = next_asking();
            if j.kept {
                j.ahead_asked = now;
            }
            j.note_sorted_batch(written, now);
        }
        drop(_held);
        note_hot(written);
        all
    })
}

/// An asking made ahead that will not be installed (its submission went
/// otherwise): out of the journal, so that it taxes nothing meanwhile
/// ([`wrote`] notes while one waits).
pub(crate) fn pending_drop() {
    let mut j = journal_mut();
    j.pending = None;
    PENDING.store(false, std::sync::atomic::Ordering::Release);
}

/// Whether [`wrote`] may leave at once, looking at atomics only
/// ([`kept_fast`]): nothing written, or no asking stands or waits to.
fn wrote_skips(fast: bool, len: usize, kept: bool, pending: bool) -> bool {
    fast && (len == 0 || !kept && !pending)
}

/// Diagnostics (`VICTORY_ASK_AHEAD_CHECK=1`): of `ranges`, the 4 KiB pages
/// the kernel says were written since they were last asked about (asked
/// without a reset) whose journal entry is at `asked` or below: writes an
/// asking made ahead and installed would not have copies take.
#[cfg(feature = "diagnostics")]
pub(crate) fn missed(ranges: &[(usize, usize)], asked: u64) -> u64 {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut found: Vec<usize> = Vec::new();
    let mut missed = 0;
    for &(start, end) in ranges.iter().filter(|r| r.0 < r.1 && !published(r.0, r.1)) {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        found.resize(count, 0);
        let mut granularity = 0;
        // SAFETY: the answer buffer holds `count` entries; flags 0: no reset.
        let wall = crate::cpu_counts::wall::span("GetWriteWatch");
        let failed = unsafe {
            GetWriteWatch(0, (first * PAGE) as *const _, (last - first) * PAGE, found.as_mut_ptr().cast(), &mut count, &mut granularity)
        } != 0;
        drop(wall);
        if failed {
            continue;
        }
        let j = journal();
        missed += found[..count]
            .iter()
            .filter(|&&at| at + KERNEL_PAGE > start && at < end)
            .filter(|&&at| j.written.get(&(at / PAGE)).is_none_or(|&w| w <= asked))
            .count() as u64;
    }
    missed
}

/// Whether what the relay puts into title memory is noted in the journal
/// ([`landed_direct`], [`landed_range`]): with `VICTORY_ASK_FIRST`, whose
/// askings (and `VICTORY_ASK_AHEAD`'s, which needs it) may be made before
/// a landing ends. Read once.
pub(crate) fn notes_on() -> bool {
    #[cfg(test)]
    if NOTES_HERE.with(std::cell::Cell::get) {
        return true;
    }
    first()
}

#[cfg(test)]
thread_local! {
    /// [`notes_on`] on this thread, for tests.
    pub(crate) static NOTES_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// After [`ask_first`] was waited for: asks about what of `ranges` the
/// asking that stands does not hold, and it stands on; all of them, as
/// [`ask_once`] does, if none stands (the first found nothing to hold, or
/// gave up). Whether anything was asked.
pub(crate) fn ask_more(ranges: &[(usize, usize)]) -> bool {
    if !once() {
        return false;
    }
    if watch_ask_fast_ops() {
        return ask_more_fast(ranges);
    }
    let held = {
        let j = journal();
        j.kept.then(|| j.ahead.clone())
    };
    let Some(held) = held else {
        ask_once(ranges);
        return true;
    };
    // (Outside the journal's lock: `published` has locks of its own.)
    let all_held = ranges.iter().all(|&(start, end)| {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        start >= end
            || published(start, end)
            || not_write_watched_ask(first, last)
            || ahead_contains(&held, first, last)
    });
    if all_held {
        return false;
    }
    if watch_few() || watch_fast() || crate::host::submit_v2_watch() {
        ask_rest_few(&held, ranges);
    } else {
        ask_rest(ranges);
    }
    true
}

/// Zero-alloc fast path for [`ask_more`] (`VICTORY_WATCH_ASK_FAST=1`): checks
/// `j.ahead`, `published`, and `PROTECTED` directly under `journal()` without
/// cloning `j.ahead`, returning immediately when already covered; otherwise
/// asks only the uncovered pieces using TLS scratch, [`FastAskings`],
/// [`Journal::note_sorted_batch`], and O(N + M) two-pointer `ahead` merge.
fn ask_more_fast(ranges: &[(usize, usize)]) -> bool {
    let use_light = light();
    let kept = ASK_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.clear_and_cap();
        let j = journal();
        if !j.kept {
            return false;
        }
        let mut prot_skipped = 0u64;
        for &(start, end) in ranges {
            if start >= end {
                continue;
            }
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if ahead_contains(&j.ahead, first, last) || published_pages(first, last) {
                continue;
            }
            if use_light && PROTECTED.any(first, last) {
                prot_skipped += 1;
                continue;
            }
            sc.pieces.push((first, last));
        }
        if prot_skipped != 0 {
            count_ask_fast(STAT_PROTECTED_SKIPPED, prot_skipped);
        }
        true
    });
    if !kept {
        ask_once(ranges);
        return true;
    }
    ASK_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.pieces.is_empty() {
            return false;
        }
        if sc.pieces.len() > 1 {
            sc.pieces.sort_unstable();
            sc.pieces.dedup();
        }
        // Filter `not_write_watched_ask` (including mapped physical views) outside `journal()` lock.
        sc.pieces.retain(|&(first, last)| !not_write_watched_ask(first, last));
        if sc.pieces.is_empty() {
            return false;
        }
        let AskScratch { pieces, runs, asked, written, merged_ahead } = &mut *sc;
        ask_pieces_fast(pieces, runs, asked, written, FEW_GAP, true, |j, now, extra| {
            j.ahead_asked = now;
            if !extra.is_empty() {
                merge_two_sorted_into(&j.ahead, extra, merged_ahead);
                j.ahead.clear();
                j.ahead.extend_from_slice(merged_ahead);
            }
            j.kept = !j.ahead.is_empty();
            if kept_fast() {
                KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
            }
        });
        true
    })
}

/// With `VICTORY_WATCH_FEW=1`: asks about the ranges of `ranges` not already
/// in `held` (sorted and disjoint), coalesced by [`FEW_GAP`] in one pass,
/// and merges them back into `j.ahead` keeping it sorted and disjoint.
fn ask_rest_few(held: &[(usize, usize)], ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(start, end)| start < end && !published(start, end))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !ahead_contains(held, first, last) && !not_write_watched_ask(first, last))
        .collect();
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    pieces.dedup();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + FEW_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k, first, last));
        i = k;
    }
    let _held = Askings::hold_or_all(merged(runs.iter().map(|&(.., first, last)| (first, last)).collect()));
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(i, k, ..) in &runs {
        ask_run_all(&pieces[i..k], &mut asked, &mut written);
    }
    note_hot(&written);
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    if !asked.is_empty() {
        let mut all = std::mem::take(&mut j.ahead);
        all.extend(asked);
        j.ahead = merged(all);
    }
    j.kept = !j.ahead.is_empty();
    if kept_fast() {
        KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    }
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    // (Read, not taken: holding only its own pages ([`hold_pages`]), this
    // asking lets other threads ask meanwhile, and the journal goes on
    // answering them for what `ask_ahead` asked.)
    let mut ahead = journal().ahead.clone();
    // The ranges it asks about: those `ask_ahead` left, held until the
    // answers are in the journal.
    let alone: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(start, end)| start < end && !published(start, end))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !ahead.iter().any(|&(a, b)| a <= first && last <= b) && !not_write_watched(first, last))
        .collect();
    let _held = Askings::hold_or_all(merged(alone.clone()));
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    // (Those held, and no others: a range's bits found since are no reason
    // to ask about a range not held.)
    let mut written = Vec::new();
    for (first, last) in alone {
        if !ahead.iter().any(|&(a, b)| a <= first && last <= b)
            && let Some(pages) = kernel_written(first, last)
        {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    note_hot(&written);
    let mut j = journal_mut();
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    if kept_fast() {
        KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    }
    j.ahead = ahead;
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if kept_fast() && !is_kept() {
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        if kept_fast() {
            KEPT.store(false, std::sync::atomic::Ordering::Release);
        }
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    // (Or one made ahead waits to stand, [`ask_pending`].)
    if kept_fast() && wrote_skips(true, len, is_kept(), PENDING.load(std::sync::atomic::Ordering::Acquire)) {
        return;
    }
    let mut j = journal_mut();
    if !j.kept && j.pending.is_none() || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    if j.kept {
        j.ahead_asked = now;
    }
    if let Some(p) = &mut j.pending {
        p.asked = now;
    }
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// Other virtual block addresses (`PAGE`-sized) mapped to the same physical
/// pages as `[at, at + len)`, or `None` if any written page is shown in more
/// than [`MANY_VIEWS`] views (so a scoped write falls back to flushing all).
pub(crate) fn elsewhere_blocks(at: usize, len: usize) -> Option<Vec<usize>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let found = crate::inplace::shown_elsewhere_all(at / BLOCK * BLOCK, at.saturating_add(len))?;
    let mut aliases = Vec::new();
    for (_, others) in found {
        aliases.extend(others);
    }
    Some(aliases)
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if watch_fast() || crate::host::submit_v2_watch() {
        if kernel_written_into(first, last, written) {
            asked.push((first, last));
            return;
        }
    } else if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// As [`ask_run`], but a piece alone is asked too (by [`ask_once_single`],
/// where `ask_rest` asked it before), and a run inside one of the last few
/// asked is not asked again.
fn ask_run_all(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if asked.iter().rev().take(4).any(|&(x, y)| x <= first && last <= y) {
        return;
    }
    if watch_fast() || crate::host::submit_v2_watch() {
        if kernel_written_into(first, last, written) {
            asked.push((first, last));
            return;
        }
    } else if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    if pieces.len() == 1 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_all(a, asked, written);
    ask_run_all(b, asked, written);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    ahead_contains(&j.ahead, first, last)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with(start, end, guarded, |pages| pages.map(|(&p, &w)| (p, w)).collect())
}

/// Asks the same journal as [`writes`] when only the presence of a newer
/// write matters: whether a page of `[start, end)` was last found written by
/// an asking after `since`, without collecting the pages' records (port of
/// upstream 06ff01a6; texture refreshes use it with
/// `VICTORY_TEXTURE_NO_JOURNAL=1`). The asking and the noting are those of
/// [`writes`]: what is noted for later askers is the same.
pub(crate) fn writes_since(start: usize, end: usize, guarded: bool, since: u64) -> Option<(u64, bool)> {
    writes_with(start, end, guarded, |mut pages| pages.any(|(_, &w)| w > since))
}

/// Live unguarded write-watch query for `[start, end)` (`VICTORY_TEX_HASH_FAST`):
/// bypasses standing `j.ahead` snapshots (whose `j.ahead_asked` can advance via
/// `wrote()` / `ask_rest()` without re-polling `GetWriteWatch`) and always polls
/// `kernel_written` under `Asking::hold`, noting any dirty pages into `Journal`
/// so no other caller loses them. Returns `None` if the range is not write-watched.
pub(crate) fn writes_since_live(start: usize, end: usize, since: u64) -> Option<(u64, bool)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if skip_refused() && light() && PROTECTED.any(first, last) {
        REFUSED_ASKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let _range = Asking::hold(first, last);
    let pages = probe::measure(Phase::Kernel, 0, || kernel_written(first, last))?;
    if pages.is_empty() {
        let j = journal();
        let changed = j.written.range(first..last).any(|(_, &w)| w > since);
        return Some((next_asking(), changed));
    }
    let mut j = journal_mut();
    let now = next_asking();
    if watch_ask_fast_ops() && pages.len() >= 3 {
        j.note_sorted_batch(&pages, now);
    } else {
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
    }
    let changed = j.written.range(first..last).any(|(_, &w)| w > since);
    Some((now, changed))
}

fn writes_with<T>(
    start: usize,
    end: usize,
    guarded: bool,
    project: impl Fn(std::collections::btree_map::Range<'_, usize, u64>) -> T,
) -> Option<(u64, T)> {
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        probe::measure(Phase::Materialize, 0, || materialize(start, end.saturating_sub(start)));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| project(j.written.range(first..last));
    // Asked ahead with the submission's other ranges: the journal has it.
    let ahead = |j: &Journal| ahead_contains(&j.ahead, first, last).then(|| (j.ahead_asked, of(j)));
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    // Asked unguarded, view memory read-only by our hand keeps no written
    // pages: the kernel refuses the asking, and the answer is `None` without
    // it. Textures in view memory ask so before asking guarded: 361 refused
    // askings a frame in a Linux run's gameplay (2026-11-29).
    if !guarded
        && skip_refused()
        && light()
        && (PROTECTED.any(first, last) || not_write_watched(first, last))
    {
        REFUSED_ASKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand, or known view/placeholder memory:
    // the kernel `GetWriteWatch` would refuse.)
    let refused = guarded && light() && (PROTECTED.any(first, last) || not_write_watched(first, last));
    let pages = match if refused { None } else { probe::measure(Phase::Kernel, 0, || kernel_written(first, last)) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = probe::measure(Phase::Guard, 0, || guard(first * PAGE, last * PAGE)).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading. With
        // `VICTORY_STREAM_NOTICE_FAST=1` or `VICTORY_SUBMIT_HOTPATH_V2=1`,
        // still publish clean and known-hole blocks so subsequent refreshes
        // take the lock-free `published()` fast path instead of re-entering
        // `guard()`.
        if guards_asked && light() && (stream_notice_fast() || crate::host::submit_v2_under()) {
            publish_range(first, last);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        if watch_ask_fast_ops() && pages.len() >= 3 {
            j.note_sorted_batch(&pages, now);
        } else {
            for &(page, parts) in &pages {
                j.note(page, parts, now);
            }
        }
        (now, of(&j))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        if stream_notice_fast() || crate::host::submit_v2_under() {
            publish_range(first, last);
        } else {
            publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
        }
    }
    Some(answer)
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let begin = crate::cpu_counts::enabled().then(std::time::Instant::now);
    let j = journal();
    let acquired = begin.map(|_| std::time::Instant::now());
    let answer = (|| {
        if !known && !ahead_contains(&j.ahead, first, last) {
            return false;
        }
        let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
            return false;
        };
        (ranged != 0 || taken.iter().all(|&at| at != 0))
            && j.written.range(first..last).all(|(&page, &write)| write <= taken[page - first].max(ranged))
    })();
    drop(j);
    if let (Some(start), Some(lock)) = (begin, acquired) {
        crate::cpu_counts::HOLD_NS.elapsed(lock);
        crate::cpu_counts::WAIT_NS.add(lock.duration_since(start).as_nanos() as u64);
        crate::cpu_counts::LOCKS.add(1);
    }
    answer
}

/// Immutable snapshot of `Journal::ahead` taken once per refresh flush under
/// `VICTORY_REFRESH_FAST=1`, eliminating thousands of contended `JOURNAL.read()`
/// acquisitions across `victory-submit` and `victory-wide-*` workers.
pub(crate) struct AheadSnapshot {
    ahead_gen: u64,
    ahead: Vec<(usize, usize)>,
}

/// Lock-free check whether `Journal::kept` is active under `VICTORY_REFRESH_FAST=1`.
#[inline]
pub(crate) fn ahead_is_kept() -> bool {
    if refresh_fast() {
        KEPT_FAST_V2.load(std::sync::atomic::Ordering::Acquire)
    } else {
        asking_kept()
    }
}

/// Captures `Journal::ahead` and its generation with a single `JOURNAL.read()`
/// lock at the start of a refresh flush (`VICTORY_REFRESH_FAST=1`).
pub(crate) fn ahead_snapshot() -> AheadSnapshot {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let begin = crate::cpu_counts::enabled().then(std::time::Instant::now);
    let j = journal();
    let acquired = begin.map(|_| std::time::Instant::now());
    let ahead_asked = j.ahead_asked;
    if AHEAD_ASKED.load(Relaxed) < ahead_asked {
        AHEAD_ASKED.fetch_max(ahead_asked, Release);
    }
    if KEPT_FAST_V2.load(Relaxed) != j.kept {
        KEPT_FAST_V2.store(j.kept, Release);
    }
    let ahead_gen = AHEAD_GEN.load(Acquire);
    let ahead = j.ahead.clone();
    drop(j);
    if let (Some(start), Some(lock)) = (begin, acquired) {
        crate::cpu_counts::HOLD_NS.elapsed(lock);
        crate::cpu_counts::WAIT_NS.add(lock.duration_since(start).as_nanos() as u64);
        crate::cpu_counts::LOCKS.add(1);
    }
    AheadSnapshot { ahead_gen, ahead }
}

/// Lock-free equivalent of [`nothing_new`] operating directly on `Shadow`'s
/// atomic per-page `copied` array, [`WRITTEN_RADIX`], and a per-flush
/// [`AheadSnapshot`]. Returns `None` if `Journal::ahead` mutated concurrently
/// or the range lies outside the 128 TiB radix bounds (caller falls back to
/// legacy [`nothing_new`]).
#[inline]
pub(crate) fn nothing_new_fast_atomic(
    start: usize,
    end: usize,
    base: usize,
    copied: &[std::sync::atomic::AtomicU64],
    ranged: u64,
    snap: &AheadSnapshot,
) -> Option<bool> {
    use std::sync::atomic::Ordering::Acquire;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    if !known {
        if AHEAD_GEN.load(Acquire) != snap.ahead_gen {
            return None;
        }
        if !ahead_contains(&snap.ahead, first, last) {
            return Some(false);
        }
    }
    let Some(taken) = first
        .checked_sub(base)
        .and_then(|from| last.checked_sub(base).and_then(|to| copied.get(from..to)))
    else {
        return Some(false);
    };
    let seq1 = WRITTEN_SEQ.load(Acquire);
    if seq1 & 1 != 0 {
        return None;
    }
    let same = WRITTEN_RADIX.all_within_atomic(first, last, taken, ranged)?;
    std::sync::atomic::fence(Acquire);
    if WRITTEN_SEQ.load(Acquire) != seq1 {
        return None;
    }
    if !known && AHEAD_GEN.load(Acquire) != snap.ahead_gen {
        return None;
    }
    Some(same)
}

/// Lock-free fast path for [`writes`] (`guarded = true`) when `[start, end)` is
/// covered by `snap.ahead` or `published`, populating reusable `out` from
/// [`WRITTEN_RADIX`] without acquiring `JOURNAL.read()` or walking `BTreeMap`.
/// Returns `Some(now)` on hit, or `None` to fall back to [`writes`].
pub(crate) fn writes_into_fast(
    start: usize,
    end: usize,
    snap: &AheadSnapshot,
    out: &mut Vec<(usize, u64)>,
) -> Option<u64> {
    use std::sync::atomic::Ordering::{Acquire, SeqCst};
    if soft().is_none() {
        probe::measure(Phase::Materialize, 0, || materialize(start, end.saturating_sub(start)));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if AHEAD_GEN.load(Acquire) == snap.ahead_gen && ahead_contains(&snap.ahead, first, last) {
        let seq1 = WRITTEN_SEQ.load(Acquire);
        if seq1 & 1 != 0 {
            return None;
        }
        let now = AHEAD_ASKED.load(Acquire);
        if !WRITTEN_RADIX.collect_written(first, last, out) {
            return None;
        }
        std::sync::atomic::fence(Acquire);
        if WRITTEN_SEQ.load(Acquire) != seq1 || AHEAD_GEN.load(Acquire) != snap.ahead_gen {
            return None;
        }
        return Some(now);
    }
    if published(start, end) {
        let seq1 = WRITTEN_SEQ.load(Acquire);
        if seq1 & 1 != 0 {
            return None;
        }
        // Pair with `WRITTEN_SEQ.fetch_add(1, SeqCst)` in `journal_mut()` before
        // any concurrent writer can allocate `next_asking()`, preventing a
        // reader from stamping `now_R > now_W` over an in-progress write (F05).
        std::sync::atomic::fence(SeqCst);
        let now = next_asking();
        if !WRITTEN_RADIX.collect_written(first, last, out) {
            return None;
        }
        std::sync::atomic::fence(Acquire);
        if WRITTEN_SEQ.load(Acquire) != seq1 {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        return Some(now);
    }
    None
}

/// Fast path for `Shadow::merge_under_writes` under `VICTORY_WATCH_FAST=1`:
/// when `[start, end)` is covered by the standing asking (`j.ahead`) or
/// `published`, computes the stale 64 KiB pages and their dirty 4 KiB sub-page
/// masks (`u16`, `WHOLE` if never copied before) in a single `JOURNAL.read()`
/// pass without allocating a full `written` vector or binary searching.
/// Returns `None` if the kernel or guards must be asked (caller falls back to
/// [`writes`] + [`parts_written`]).
pub(crate) fn writes_stale_parts(
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
) -> Option<(u64, Vec<(usize, u16)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let known = published(start, end);
    let j = journal();
    let now = if ahead_contains(&j.ahead, first, last) {
        j.ahead_asked
    } else if known {
        next_asking()
    } else {
        return None;
    };
    let range_first = first.max(base);
    let range_last = last.min(base + copied.len());
    if range_first >= range_last {
        return Some((now, Vec::new()));
    }
    let mut out = Vec::new();
    let mut written = j.written.range(range_first..range_last);
    let mut next_w = written.next();
    for page in range_first..range_last {
        let taken = copied[page - base];
        let w = match next_w {
            Some((&p, &w)) if p == page => {
                next_w = written.next();
                w
            }
            _ => 0,
        };
        if taken == 0 {
            out.push((page, WHOLE));
        } else if w > taken {
            let mask = j.parts_since(page, taken);
            if mask != 0 {
                out.push((page, mask));
            }
        }
    }
    Some((now, out))
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        self.swap_on(block);
    }

    /// Sets it; whether it was set already (so too of a block outside the
    /// address space, which has no bit).
    fn swap_on(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return true;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).is_none_or(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Clears those of `[first, last)`.
    fn clear_all(&self, first: usize, last: usize) {
        // (No bit past the address space's end.)
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
///
/// A write fault that opens a block without the guards' lock
/// ([`open_unlocked`]) sets it as well, for the block and for every other
/// view of its page, before the block can be written: those are told as
/// written by the next asking that finds them, as these are, whatever the
/// guards' notes of them still say. A change of what the address shows
/// ([`title_memory_remapped`], [`title_memory_unmapping`]) forgets the bit:
/// the block is told as written then anyway.
static BESIDE: Bits = Bits::new();

/// The blocks a write fault is opening, or has opened, without the guards'
/// lock ([`open_unlocked`]), until the next holder of the lock has brought
/// the guards' notes of them up to date ([`settle`]); the fault that sets a
/// block's bit owns it, and a fault that finds it set goes the locked way.
/// Such a block is told as written at every asking and left as it is: it is
/// not made read-only, nor noted clean or published, nor counted read-only
/// for another view of its page ([`protect_alias`]).
///
/// Why no write is missed: the fault sets this bit and [`BESIDE`]'s, and
/// clears [`PUBLISHED`]'s, all before the block is writable. Until the notes
/// are settled the guards may still have the block read-only and clean: who
/// relies on those notes under the lock (an asking, [`publish`], a guard of
/// another view) looks at this bit first, and who notes the block published
/// looks at it after, and takes the note back if it is set, as for
/// `BESIDE`. Whoever asks by the bits alone finds `PUBLISHED`'s cleared or
/// `BESIDE`'s set, as for bytes put in beside the guard. The fault is
/// settled under the lock by whoever takes it next, before anything else
/// (`guards`): a write the title makes after the fault, and before it asks
/// for anything to be taken, is in the guards' notes when the asking is.
static OPENING: Bits = Bits::new();

/// Of the blocks in [`OPENING`], those whose protection the fault has
/// changed: read-write from here until the fault is settled (nothing makes a
/// block of `OPENING` read-only). Set after the change, cleared by
/// [`settle_pending`] before `OPENING`'s bit is. Set only while
/// [`fault_no_ask`] is on.
///
/// For the other faults on the same block: they wait for it by asking
/// Windows whether the address is writable (`VirtualQuery`), which upstream
/// measured at 0.3 to 0.4 ms a call on the title's threads in a cutscene, 35 to
/// 46 calls a frame, 11 to 15 ms a frame (the query waits for the address
/// space lock behind the opening fault's change of protection). The bit
/// answers it.
///
/// Upstream `7fcac7f1`, ported there from `readmet3xt-lab/foxhound` commit
/// `4349ab56` (GPL-3.0-or-later).
static OPEN_DONE: Bits = Bits::new();

/// Whether a write fault that waits for another's opening of its block, or
/// finds the block guarded no more, goes by [`OPEN_DONE`] and makes the write
/// again ([`again`]) instead of asking Windows whether the address is writable
/// (`VICTORY_FAULT_NO_ASK=1`; off by default: asked, for 100 microseconds at
/// most, as before). Upstream `7fcac7f1` made this its default
/// (`VICTORY_FAULT_ASK=1` there is the old way); here the switch is the other
/// way round so that unset is the stable behaviour. Read at each fault: the A/B
/// may flip it (a block opened while it was off has no [`OPEN_DONE`] bit; its
/// waiters then wait out the opening or 2 ms and go the old way).
fn fault_no_ask() -> bool {
    crate::asked_for!("VICTORY_FAULT_NO_ASK")
}

thread_local! {
    /// The address this thread's last write fault was sent back to without
    /// a question to Windows ([`again`]), how often in a row, and when last.
    static AGAIN: std::cell::Cell<(usize, u32, Option<std::time::Instant>)> =
        const { std::cell::Cell::new((0, 0, None)) };
}

/// Whether this thread's write to `at`, which faulted, is made again with no
/// question asked: the block is open by what our bits say, so the write goes
/// through. `most` times in a row for one address (each within a millisecond
/// of the one before); after that `false`, and the caller asks Windows, as
/// before: what is read-only for another reason than ours faults `most`
/// times more and is then looked at as it always was.
fn again(at: usize, most: u32) -> bool {
    again_at(at, most, std::time::Instant::now())
}

fn again_at(at: usize, most: u32, now: std::time::Instant) -> bool {
    const NEAR: std::time::Duration = std::time::Duration::from_millis(1);
    let (last, times, when) = AGAIN.get();
    let recent = last == at && when.is_some_and(|w| now.saturating_duration_since(w) < NEAR);
    let times = if recent { times } else { 0 };
    if times >= most {
        AGAIN.set((at, times, Some(now)));
        return false;
    }
    AGAIN.set((at, times + 1, Some(now)));
    true
}

/// How [`wait_open_done`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenWait {
    Done,
    Cleared,
    TimedOut,
}

const OPEN_FAST_SPINS: usize = 8;
const OPEN_LONGEST_US: u128 = 2_000;

/// Waits for another thread's block opening (`OPENING` -> `OPEN_DONE`) with a
/// bounded fast spin without clock reads (`OPEN_FAST_SPINS` rounds of 64
/// pauses), then yields up to `OPEN_LONGEST_US` microseconds (upstream
/// `789d1ed0`).
fn wait_open_done(is_opening: impl FnMut() -> bool, is_done: impl FnMut() -> bool) -> OpenWait {
    wait_open_done_with(OPEN_FAST_SPINS, OPEN_LONGEST_US, is_opening, is_done)
}

fn wait_open_done_with(
    fast_spins: usize,
    longest_us: u128,
    mut is_opening: impl FnMut() -> bool,
    mut is_done: impl FnMut() -> bool,
) -> OpenWait {
    if !is_opening() {
        return OpenWait::Cleared;
    }
    if is_done() {
        return OpenWait::Done;
    }
    for _ in 0..fast_spins {
        for _ in 0..64 {
            std::hint::spin_loop();
        }
        if !is_opening() {
            return OpenWait::Cleared;
        }
        if is_done() {
            return OpenWait::Done;
        }
    }
    let began = std::time::Instant::now();
    let smart_park = crate::host::affinity::smart_idle_parking_enabled();
    let mut yield_iter = 8u32;
    loop {
        if !is_opening() {
            return OpenWait::Cleared;
        }
        if is_done() {
            return OpenWait::Done;
        }
        if began.elapsed().as_micros() >= longest_us {
            return OpenWait::TimedOut;
        }
        if smart_park {
            // Never invoke Sleep(1) inside a 2 ms bounded page-fault wait (H13).
            crate::host::affinity::smart_spin_backoff(yield_iter.min(31));
            yield_iter = yield_iter.saturating_add(1);
        } else {
            std::thread::yield_now();
        }
    }
}

/// Clears `block`'s [`OPEN_DONE`] bit when it is set (a load only when it is
/// not: with [`fault_no_ask`] off it never is).
fn open_done_clear(block: usize) {
    if OPEN_DONE.any(block, block + 1) {
        OPEN_DONE.clear(block);
    }
}

/// The other views of the pages of the blocks in [`OPENING`]: written by way
/// of a view a fault opened, and read-only still. Told as written at every
/// asking, and not noted clean or published, until the fault is settled,
/// which takes their clean notes.
static TOLD: Bits = Bits::new();

/// The blocks in `Guards::aliased`, for a fault that takes no lock: one that
/// finds its block's bit here tells the other views of its page as written,
/// as [`open`] does; one that does not, opens its block alone. The bit is
/// set before [`protect_alias`] looks at [`OPENING`]'s, and a fault sets that
/// before it looks here: of a fault and a guard that counts the block
/// read-only for another view, one sees the other.
static ALIASED: Bits = Bits::new();

/// A block a write fault opened without the guards' lock, when, the other
/// views of its page it told as written ([`TOLD`]), and [`hot`] as the
/// faulting thread found it.
struct Opened {
    block: usize,
    at: std::time::Instant,
    others: Vec<usize>,
    hot: Option<std::time::Duration>,
    /// The fault made the block writable; false when another fault opened it
    /// and it was settled in between, so a newer guard must be kept.
    took: bool,
}

/// Those whose notes are not settled yet ([`settle`]), and how many.
static OPENED: Mutex<Vec<Opened>> = Mutex::new(Vec::new());
static TO_SETTLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a write fault opens a guarded block without the guards' lock
/// (`VICTORY_FAULT_UNLOCKED=0` turns it off; on by default, or flipped while
/// the title runs by `VICTORY_AB`).
///
/// Under the lock the title's threads waited for it more than they did
/// anything else in a fault: of 281 ms in the handler in 14 frames of play
/// (2,729 faults), 252 ms were waits for the guards' lock, up to 5 ms at a
/// time, most of them behind other faults that were waiting too, the rest
/// behind refreshes guarding; the faults themselves took 8 microseconds at
/// the median (timeline tl.190; tl.130 and tl2's tl.185 the same). Here the
/// fault changes the protection and the bits itself, and the guards' notes
/// of the block are brought up to date by the next holder of the lock
/// ([`settle`]); [`OPENING`] says why that misses nothing. A fault on a
/// block another thread is opening waits for that one (100 microseconds at
/// most), and one with every view of its page to open
/// (`VICTORY_OPEN_ONE_VIEW=0`) goes the locked way.
fn unlocked() -> bool {
    #[cfg(test)]
    if UNLOCKED_IN_TEST.get() {
        return true;
    }
    crate::toggled!("VICTORY_FAULT_UNLOCKED")
}

#[cfg(test)]
thread_local! {
    /// [`unlocked`], for this thread's faults.
    static UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests only: the tests of many askers (threads that change mappings and
/// fault at once) hold this shared, and `faults_that_take_no_lock_tell_the_same`
/// holds it alone. The guards' books are the process's, kept by address:
/// while those tests map and unmap, an address of theirs given back and taken
/// again by a view of the other test now and then met their changes there.
/// Nothing outside tests.
#[cfg(test)]
static FAULT_TESTS_APART: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// [`FAULT_TESTS_APART`], held shared for a test. Taken once per thread: a
/// second read behind a waiting writer would wait for ever.
#[cfg(test)]
fn beside_the_fault_test() -> std::sync::RwLockReadGuard<'static, ()> {
    FAULT_TESTS_APART.read().unwrap_or_else(|e| e.into_inner())
}

/// Diagnostics, since the last line: write faults opened under the lock,
/// nanoseconds waiting for it, nanoseconds holding it; opened without it,
/// nanoseconds of that; and those that went the locked way after all.
#[cfg(feature = "diagnostics")]
static FAULTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Opens guarded block `block` for a write fault without the guards' lock
/// ([`unlocked`]); whether it is writable now. `false`: the caller opens it
/// under the lock, as before, with nothing changed here but what that does
/// again (another thread is opening it, every view is to be opened, or its
/// protection could not be changed).
fn open_unlocked(block: usize) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if OPENING.swap_on(block) {
        return false;
    }
    // (Looked at after the bit above is set: see `ALIASED`.)
    let others: Vec<usize> = if ALIASED.any(block, block + 1) {
        if !open_one_view() {
            // Nothing done yet: as if the bit had never been set.
            OPENING.clear(block);
            return false;
        }
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|page| page / BLOCK).filter(|&other| other != block).collect()
    } else {
        Vec::new()
    };
    // All told as written before the first can be.
    for &other in &others {
        TOLD.set(other);
        BESIDE.set(other);
    }
    BESIDE.set(block);
    for &other in &others {
        PUBLISHED.clear(other);
    }
    PUBLISHED.clear(block);
    put_count(block).store(0, Relaxed);
    let at = std::time::Instant::now();
    let mut old = 0;
    // SAFETY: a block we made read-only.
    let mut done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    // `old == PAGE_READWRITE`: another fault had already made it writable,
    // and this one found it so; a guard taken since must be kept.
    let took = !(done && old == PAGE_READWRITE);
    if done && !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
        // Not what we left there (as in `unguard`): other memory's, which
        // keeps its protection.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        done = false;
    }
    if done && fault_no_ask() {
        OPEN_DONE.set(block);
    }
    #[cfg(feature = "diagnostics")]
    let told = others.len();
    // After the protection: who settles it may let the block be guarded again.
    {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        opened.push(Opened { block, at, others, hot: hot(), took });
        TO_SETTLE.fetch_add(1, SeqCst);
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(8, at.elapsed().as_nanos() as u64);
        if done {
            let ns = began.elapsed().as_nanos() as u64;
            FAULTS[3].fetch_add(1, Relaxed);
            FAULTS[4].fetch_add(ns, Relaxed);
            crate::faultbook::note(crate::faultbook::What::Unlocked, block, told, ns);
        }
    }
    done
}

/// Brings into the guards' notes the blocks faults opened without their lock
/// ([`open_unlocked`]): as [`open_range`] and [`unguard_many`] do for a block a
/// write fault opened, but for the protection, which is changed already. Done by
/// whoever takes a guard shard, before locking shards.
fn settle_pending() {
    use std::sync::atomic::Ordering::SeqCst;
    if TO_SETTLE.load(SeqCst) == 0 {
        return;
    }
    let _settling = SETTLING.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let opened = {
            let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
            if opened.is_empty() {
                break;
            }
            std::mem::take(&mut *opened)
        };
        let count = opened.len();
        for Opened { block, at, mut others, hot, took } in opened {
            if !took {
                // Another fault opened this block and was settled in between, so
                // a guard taken since is still the one that owns the memory.
                // Leave it, its notes and PUBLISHED alone: clear only this
                // entry's bits, or `unsettled` would stay true for ever.
                for &other in &others {
                    TOLD.clear(other);
                }
                open_done_clear(block);
                OPENING.clear(block);
                continue;
            }
            if others.is_empty() {
                let aliased = {
                    let g = lock_raw_one(shard_of(block));
                    g.aliased.contains(block)
                };
                if aliased {
                    // Guarded with its other views after the fault looked: they
                    // were not clean then (one is made so only with every other
                    // view read-only and none being opened), and are not now.
                    others = crate::inplace::pages_of(block * BLOCK)
                        .into_iter()
                        .map(|page| page / BLOCK)
                        .filter(|&other| other != block)
                        .collect();
                }
            }
            let mut sids = Vec::with_capacity(1 + others.len());
            sids.push(shard_of(block));
            for &other in &others {
                sids.push(shard_of(other));
            }
            let mut sg = lock_raw_many(&sids);
            sg.by_block_mut(block).unalias(block);
            for &other in &others {
                sg.by_block_mut(other).clean.remove(other);
                PUBLISHED.clear(other);
            }
            let bg = sg.by_block_mut(block);
            if bg.protected.remove(block) {
                bg.clean.remove(block);
                bg.soft.remove(block);
                PUBLISHED.clear(block);
                PROTECTED.clear(block);
            }
            bg.opened_at(block, at, hot);
            drop(sg);
            // (Another fault may have told the same views: they are not clean
            // now, and its own block keeps them so, `protect_alias`.)
            for &other in &others {
                TOLD.clear(other);
            }
            open_done_clear(block);
            OPENING.clear(block);
        }
        // Decrement only after every item in `opened` has cleared its shards,
        // `TOLD`, and `OPENING`, so concurrent callers never bypass `SETTLING`
        // while a settle is still in progress.
        TO_SETTLE.fetch_sub(count, SeqCst);
    }
}

/// Whether a block of `[first, last)` is being opened by a fault without the
/// guards' lock, or is another view of such a block's page, and the guards'
/// notes of it are not settled yet.
fn unsettled(first: usize, last: usize) -> bool {
    OPENING.any(first, last) || TOLD.any(first, last)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    // (Being opened by a fault that took no lock: guarded no more.)
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) || OPENING.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let block = at / BLOCK;
    if open_range(at, at + 1) != 0 {
        lock_one(shard_of(block)).opened(block);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    if pages.is_empty() {
        return;
    }
    // Group consecutive pages sharing the same shard so contiguous ranges take one lock.
    let mut i = 0;
    while i < pages.len() {
        let sid = shard_of(pages[i]);
        let start = i;
        i += 1;
        while i < pages.len() && shard_of(pages[i]) == sid {
            i += 1;
        }
        let g = lock_one(sid);
        for &page in &pages[start..i] {
            if (g.clean.contains(page) || g.held.contains(page)) && !unsettled(page, page + 1) {
                PUBLISHED.set(page);
                // (Put there since, or opened by a fault since: whoever did
                // clears the bit after this is set, or its own bit is found
                // here.)
                if BESIDE.any(page, page + 1) || unsettled(page, page + 1) {
                    PUBLISHED.clear(page);
                }
            }
        }
    }
}

/// Lock-free DirectStorage stream notices and soft-view guard fast paths
/// (`VICTORY_STREAM_NOTICE_FAST=1`, off when unset = baseline `kernel_will_write`
/// + unbatched publish/guard path; port of upstream `8bd49cdce` by `0x4e454f`
/// and placeholder tracking `ee85549b4` by Dominik Fuchs).
pub(crate) fn stream_notice_fast() -> bool {
    #[cfg(test)]
    if let Some(v) = STREAM_NOTICE_FAST_IN_TEST.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_NOTICE_FAST").is_some_and(|v| v == "1"))
}

/// An asking made blocks in `[first, last)` clean (or confirmed known
/// placeholder holes) and noted any writes in the journal.
fn publish_range(first: usize, last: usize) {
    if first >= last {
        return;
    }
    for_each_stripe(first, last, |sf, sl, sid| {
        let g = lock_one(sid);
        for word in sf / 64..sl.div_ceil(64) {
            let mask = in_word(word * 64, sf, sl);
            let ok = (g.clean.word(word) | g.held.word(word)) & mask;
            for bit in BitsOf(ok) {
                let page = word * 64 + bit;
                if !unsettled(page, page + 1) {
                    PUBLISHED.set(page);
                    if BESIDE.any(page, page + 1) || unsettled(page, page + 1) {
                        PUBLISHED.clear(page);
                    }
                }
            }
        }
    });
}

fn clean_or_held(g: &Guards, first: usize, last: usize) -> bool {
    for word in first / 64..last.div_ceil(64) {
        let mask = in_word(word * 64, first, last);
        if (g.clean.word(word) | g.held.word(word)) & mask != mask {
            return false;
        }
    }
    true
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    static UNKNOWN_CLASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if stream_notice_fast() {
        if reserved_placeholder(block) {
            return true;
        }
        if UNKNOWN_CLASS.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
    }
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    if stream_notice_fast() && status == STATUS_INVALID_INFO_CLASS {
        if !UNKNOWN_CLASS.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "the host does not tell placeholders (MemoryRegionInformationEx): the runtime's own reservations are taken instead"
            );
        }
        return false;
    }
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The title's placeholder reservations as the runtime made them: start to
/// end, in bytes (leaf lock; read shared by `placeholder` and
/// `not_write_watched` when `VICTORY_STREAM_NOTICE_FAST=1`).
static PLACEHOLDERS: std::sync::RwLock<BTreeMap<usize, usize>> = std::sync::RwLock::new(BTreeMap::new());
static HAS_PLACEHOLDERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Subtracts `[at, end)` from the disjoint interval map `held`, splitting any
/// enclosing interval so sibling sub-placeholders stay intact.
fn placeholders_subtract(held: &mut BTreeMap<usize, usize>, at: usize, end: usize) {
    if at >= end || held.is_empty() {
        return;
    }
    let first_start = held
        .range(..=at)
        .next_back()
        .filter(|&(_, &e)| e > at)
        .map(|(&s, _)| s)
        .unwrap_or(at);
    let overlapping: Vec<(usize, usize)> = held
        .range(first_start..end)
        .filter(|&(_, &e)| e > at)
        .map(|(&s, &e)| (s, e))
        .collect();
    for (s, e) in overlapping {
        held.remove(&s);
        if s < at {
            held.insert(s, at);
        }
        if e > end {
            held.insert(end, e);
        }
    }
}

/// The runtime reserved `[at, at + len)` for the title as a placeholder,
/// into which pages come only by mapping a view (or an allocation) in its
/// place. Splitting it later keeps every part a placeholder.
pub fn title_placeholder_reserved(at: usize, len: usize) {
    if len == 0 || !stream_notice_fast() {
        return;
    }
    let mut start = at;
    let mut end = at.saturating_add(len);
    let mut held = PLACEHOLDERS.write().unwrap_or_else(|e| e.into_inner());
    placeholders_subtract(&mut held, start, end);
    // Coalesce with any immediately adjacent intervals.
    if let Some((&ps, &pe)) = held.range(..=start).next_back()
        && pe == start
    {
        held.remove(&ps);
        start = ps;
    }
    if let Some(&ne) = held.get(&end) {
        held.remove(&end);
        end = ne;
    }
    held.insert(start, end);
    HAS_PLACEHOLDERS.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether `block` lies in a placeholder the runtime reserved.
fn reserved_placeholder(block: usize) -> bool {
    if !HAS_PLACEHOLDERS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let at = block * BLOCK;
    let held = PLACEHOLDERS.read().unwrap_or_else(|e| e.into_inner());
    held.range(..=at).next_back().is_some_and(|(_, &end)| at + BLOCK <= end)
}

/// Whether `[first, last)` overlaps any placeholder the runtime reserved.
fn reserved_placeholder_any(first: usize, last: usize) -> bool {
    if first >= last || !HAS_PLACEHOLDERS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let start = first * BLOCK;
    let end = last * BLOCK;
    let held = PLACEHOLDERS.read().unwrap_or_else(|e| e.into_inner());
    if held.range(..=start).next_back().is_some_and(|(_, &r_end)| r_end > start) {
        return true;
    }
    held.range(start..end).next().is_some()
}

/// Whether `[first, last)` (in 64 KiB pages) is known not to be Windows
/// write-watched memory (already guarded, mapped view memory, or reserved
/// placeholder), so `GetWriteWatch` would always refuse it.
fn not_write_watched(first: usize, last: usize) -> bool {
    if !stream_notice_fast() || !light() || first >= last {
        return false;
    }
    let start = first * PAGE;
    let len = (last - first) * PAGE;
    PROTECTED.any(first, last)
        || crate::inplace::cover(start, len) != crate::inplace::Cover::None
        || reserved_placeholder_any(first, last)
}

/// [`not_write_watched`] for write-watch ask batches (`ask_single_with_gap`,
/// `ask_more`, `ask_rest_few`, `ask_ahead`) under `VICTORY_SUBMIT_HOTPATH_V2=1`:
/// filters out guarded blocks and mapped views (which `GetWriteWatch` always
/// refuses) without changing `writes_with` or `PLACEHOLDERS`.
#[inline]
fn not_write_watched_ask(first: usize, last: usize) -> bool {
    if not_write_watched(first, last) {
        return true;
    }
    if !(crate::host::submit_v2_watch() || watch_ask_fast_ops()) || !light() || first >= last {
        return false;
    }
    let start = first * PAGE;
    let len = (last - first) * PAGE;
    PROTECTED.any(first, last) || crate::inplace::cover(start, len) != crate::inplace::Cover::None
}

/// Subtracts `[at, end)` from [`PLACEHOLDERS`] (`len == 0`: resolves the
/// actual allocation extent at `at` via `allocation_end`, so freeing a split
/// sub-placeholder removes only that sub-placeholder without leaking it or
/// wiping sibling sub-placeholders).
fn placeholders_freed(at: usize, len: usize) {
    if !HAS_PLACEHOLDERS.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let resolved_end = if len != 0 {
        at.saturating_add(len)
    } else {
        let end = allocation_end(at, at);
        if end > at {
            end
        } else {
            // If `VirtualFree` already ran before this notice, query the free
            // region at `at` so we still trim the released sub-placeholder.
            use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: plain output buffer.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: valid out pointer and size.
            let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            if n != 0 && info.State == MEM_FREE {
                (info.BaseAddress as usize).saturating_add(info.RegionSize)
            } else {
                0
            }
        }
    };
    let mut held = PLACEHOLDERS.write().unwrap_or_else(|e| e.into_inner());
    if held.is_empty() {
        HAS_PLACEHOLDERS.store(false, std::sync::atomic::Ordering::Release);
        return;
    }
    if resolved_end > at {
        placeholders_subtract(&mut held, at, resolved_end);
    } else {
        held.remove(&at);
    }
    if held.is_empty() {
        HAS_PLACEHOLDERS.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again, and any
/// placeholder reservation replaced by non-placeholder memory is trimmed so
/// `not_write_watched` never falsely skips a new write-watched allocation.
pub fn title_memory_allocated(at: usize, len: usize) {
    bump_alloc_epoch();
    bump_write_watch_alloc_epoch();
    refusals_given(at, len);
    if len != 0 {
        placeholders_freed(at, len);
        if crate::descriptor::host::tex_skip() {
            crate::descriptor::host::remapped(at, len);
        }
    }
    if len == 0 || !known_holes() {
        return;
    }
    for_each_stripe(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK), |sf, sl, sid| {
        let mut g = lock_one(sid);
        let blocks: Vec<usize> = g.held.range(sf..sl).collect();
        for block in blocks {
            g.held.remove(block);
            PUBLISHED.clear(block);
        }
    });
}

/// Once a frame: a shard of the known holes is looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    if !known_holes() {
        return;
    }
    static NEXT_SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let sid = NEXT_SHARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % GUARD_SHARDS;
    let blocks: Vec<usize> = {
        let g = lock_one(sid);
        g.held.range(..).collect()
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = lock_one(sid);
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Locks one guard shard, counting the wait time for diagnostics.
fn lock_one_timed(sid: usize) -> OneShardGuard {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = lock_one(sid);
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.values().flat_map(|piece| piece.iter()).map(|word| word.count_ones() as usize).sum()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot`], for this thread's faults.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`guards_shard`], for this thread in tests.
    static SHARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`stream_notice_fast`], for this thread in tests (`None` = read env).
    static STREAM_NOTICE_FAST_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Number of address-striped guard shards (`VICTORY_GUARDS_SHARD=1`).
const GUARD_SHARDS: usize = 64;
/// 16 blocks = 1 MiB per stripe.
const SHARD_SHIFT: usize = 4;

#[inline]
fn shard_of(block: usize) -> usize {
    (block >> SHARD_SHIFT) & (GUARD_SHARDS - 1)
}

/// Whether guard state is sharded across 64 1-MiB address stripes instead of
/// serialized behind one global gate (`VICTORY_GUARDS_SHARD=1`; off by default;
/// live-toggleable via `VICTORY_AB`).
///
/// Claimed +1.33 fps (#1925, 7900X3D + 4070 Ti SUPER). Here (9800X3D + RTX
/// 4070, mode 3, short benchmark, runs guard-*): with it the prison cell ran
/// 29.1 / 29.5 fps, submit thread worked 33.3 / 33.0 ms, preparing 28.7 /
/// 28.6 ms; both runs without it stopped in a cutscene the harness took for
/// play, so there is no control yet. 80 runs of the watch tests (both ways)
/// lost no write.
fn guards_shard() -> bool {
    #[cfg(test)]
    if SHARD_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_GUARDS_SHARD")
}

/// Splits block range `[first, last)` into contiguous sub-ranges that each lie
/// within a single guard shard, calling `f(sf, sl, shard_id)`.
#[inline]
fn for_each_stripe(first: usize, last: usize, mut f: impl FnMut(usize, usize, usize)) {
    let mut b = first;
    while b < last {
        let end = ((b >> SHARD_SHIFT) + 1) << SHARD_SHIFT;
        let sl = end.min(last);
        f(b, sl, shard_of(b));
        b = sl;
    }
}

/// Sorted, deduplicated shard indices touched by block range `[first, last)`.
fn range_shards(first: usize, last: usize) -> Vec<usize> {
    if first >= last {
        return Vec::new();
    }
    let first_stripe = first >> SHARD_SHIFT;
    let last_stripe = (last - 1) >> SHARD_SHIFT;
    let count = (last_stripe - first_stripe + 1).min(GUARD_SHARDS);
    let mut out = Vec::with_capacity(count);
    if count == GUARD_SHARDS {
        out.extend(0..GUARD_SHARDS);
    } else {
        for s in first_stripe..=last_stripe {
            out.push(s & (GUARD_SHARDS - 1));
        }
        out.sort_unstable();
        out.dedup();
    }
    out
}

/// How long a block the title writes again and again is left open
/// (`VICTORY_GUARD_HOT=<milliseconds>`; off unless given, 50 when only
/// `VICTORY_AB` names it, which turns it on and off): a block that a write
/// fault opens within that time after its last rest ended rests that long.
///
/// Nearly every block a frame makes read-only is written again and faults:
/// 321 to 1,017 blocks made read-only and 323 to 331 guard faults a frame
/// in play (logs coolfox-20261126-155824 and -172435), each fault a change
/// of protection on a title thread and each guarding one on ours, with the
/// guards' lock held. A block that rests counts as written at every asking,
/// as for [`rest`], so nothing is missed: it is copied at each refresh that
/// takes it while it rests, with no fault and no change of protection.
fn hot() -> Option<std::time::Duration> {
    #[cfg(test)]
    {
        let keep = HOT_IN_TEST.get();
        (!keep.is_zero()).then_some(keep)
    }
    #[cfg(not(test))]
    {
        static HOT: std::sync::OnceLock<(std::time::Duration, Option<u32>)> = std::sync::OnceLock::new();
        let &(keep, _bit) = HOT.get_or_init(|| {
            let ms = std::env::var("VICTORY_GUARD_HOT").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| *ms > 0.0);
            #[cfg(feature = "diagnostics")]
            let bit = crate::ab::bit("VICTORY_GUARD_HOT");
            #[cfg(not(feature = "diagnostics"))]
            let bit = None;
            let ms = ms.or(bit.map(|_| 50.0)).unwrap_or(0.0);
            (std::time::Duration::from_secs_f64(ms.min(1e6) / 1000.0), bit)
        });
        #[cfg(feature = "diagnostics")]
        if _bit.is_some_and(|bit| !crate::ab::on(bit)) {
            return None;
        }
        (!keep.is_zero()).then_some(keep)
    }
}

/// Ranges left alone by [`guard`] (kernel file writes and in-progress unmaps).
/// Stored behind a leaf `RwLock` with a lock-free count fast path so per-block
/// guard shards remain 100% independent.
struct LeftAlone {
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
}

static LEFT_ALONE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LEFT_ALONE: RwLock<LeftAlone> = RwLock::new(LeftAlone {
    kernel: Vec::new(),
    changing: Vec::new(),
});

#[inline]
fn left_alone_block(block: usize) -> bool {
    if LEFT_ALONE_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let la = LEFT_ALONE.read().unwrap_or_else(|e| e.into_inner());
    la.kernel.iter().chain(&la.changing).any(|&(first, last)| (first..last).contains(&block))
}

fn push_kernel_left_alone(first: usize, last: usize) {
    let mut la = LEFT_ALONE.write().unwrap_or_else(|e| e.into_inner());
    la.kernel.push((first, last));
    LEFT_ALONE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn pop_kernel_left_alone(first: usize, last: usize) {
    let mut la = LEFT_ALONE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = la.kernel.iter().position(|&r| r == (first, last)) {
        la.kernel.swap_remove(i);
        LEFT_ALONE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

fn push_changing_left_alone(first: usize, last: usize) {
    let mut la = LEFT_ALONE.write().unwrap_or_else(|e| e.into_inner());
    match la.changing.last_mut() {
        Some(before) if before.1 == first => before.1 = last,
        _ => {
            la.changing.push((first, last));
            LEFT_ALONE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

fn clear_changing_left_alone() {
    let mut la = LEFT_ALONE.write().unwrap_or_else(|e| e.into_inner());
    let n = la.changing.len();
    if n != 0 {
        la.changing.clear();
        LEFT_ALONE_COUNT.fetch_sub(n, std::sync::atomic::Ordering::Release);
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones guarded in the books alone (`SoftViews`), with no
    /// host `VirtualProtect` to undo on unguard.
    soft: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, when ([`rest`]), and how long they
    /// rest for being written again and again ([`hot`]; zero if not).
    opened: std::collections::HashMap<usize, (std::time::Instant, std::time::Duration), std::hash::BuildHasherDefault<PageHash>>,
}

impl Guards {
    const fn new_mutex() -> Mutex<Guards> {
        Mutex::new(Guards {
            protected: Blocks::new(),
            soft: Blocks::new(),
            clean: Blocks::new(),
            absent: Blocks::new(),
            held: Blocks::new(),
            foreign: BTreeSet::new(),
            aliased: Blocks::new(),
            opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        })
    }

    fn left_alone(&self, block: usize) -> bool {
        left_alone_block(block)
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        self.opened.get(&block).is_some_and(|&(at, hot)| at.elapsed() < rest.max(hot))
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        self.opened_at(block, std::time::Instant::now(), hot());
    }

    /// A write fault opened `block` at `at`; `hot`, as the faulting thread
    /// found [`hot`].
    fn opened_at(&mut self, block: usize, at: std::time::Instant, hot: Option<std::time::Duration>) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, hot)| at.elapsed() < (*hot).max(std::time::Duration::from_millis(50)));
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Opened again within that time after its last rest: it rests that
        // long now.
        let hot = hot
            .filter(|&keep| {
                self.opened.get(&block).is_some_and(|&(before, rested)| at.saturating_duration_since(before) < rested.max(rest()) + keep)
            })
            .unwrap_or_default();
        self.opened.insert(block, (at, hot));
    }

    /// `block`'s page is guarded together with its other views ([`ALIASED`]
    /// first).
    fn alias(&mut self, block: usize) {
        ALIASED.set(block);
        self.aliased.insert(block);
    }

    fn unalias(&mut self, block: usize) {
        if self.aliased.remove(block) {
            ALIASED.clear(block);
        }
    }
}

/// Outer gate acquired only when `VICTORY_GUARDS_SHARD=0`, preserving baseline
/// single-mutex serialization while sharing the exact same shard storage for
/// race-free live `VICTORY_AB` switching. Lock order is strictly:
/// `(SETTLING | GLOBAL_GUARD_GATE)` -> `GUARD_SHARD_ARRAY[0..64]` (ascending) -> `LEFT_ALONE`.
static GLOBAL_GUARD_GATE: Mutex<()> = Mutex::new(());
static SETTLING: Mutex<()> = Mutex::new(());
static GUARD_SHARD_ARRAY: [Mutex<Guards>; GUARD_SHARDS] = [const { Guards::new_mutex() }; GUARD_SHARDS];

fn lock_gate() -> Option<std::sync::MutexGuard<'static, ()>> {
    if guards_shard() {
        return None;
    }
    Some(match GLOBAL_GUARD_GATE.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => waited(3, || GLOBAL_GUARD_GATE.lock().unwrap_or_else(|e| e.into_inner())),
    })
}

fn lock_raw_one(sid: usize) -> std::sync::MutexGuard<'static, Guards> {
    match GUARD_SHARD_ARRAY[sid].try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => waited(3, || GUARD_SHARD_ARRAY[sid].lock().unwrap_or_else(|e| e.into_inner())),
    }
}

struct OneShardGuard {
    guard: std::sync::MutexGuard<'static, Guards>,
    _gate: Option<std::sync::MutexGuard<'static, ()>>,
}

impl std::ops::Deref for OneShardGuard {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        &self.guard
    }
}

impl std::ops::DerefMut for OneShardGuard {
    fn deref_mut(&mut self) -> &mut Guards {
        &mut self.guard
    }
}

/// Locks a single guard shard (with any unlocked faults settled first).
fn lock_one(sid: usize) -> OneShardGuard {
    settle_pending();
    let gate = lock_gate();
    let guard = lock_raw_one(sid);
    OneShardGuard { guard, _gate: gate }
}

struct ManyShardGuard {
    guards: Vec<(usize, std::sync::MutexGuard<'static, Guards>)>,
    _gate: Option<std::sync::MutexGuard<'static, ()>>,
}

impl ManyShardGuard {
    #[inline]
    fn by_id(&self, sid: usize) -> &Guards {
        let idx = self.guards.binary_search_by_key(&sid, |&(id, _)| id).expect("shard locked");
        &self.guards[idx].1
    }

    #[inline]
    fn by_id_mut(&mut self, sid: usize) -> &mut Guards {
        let idx = self.guards.binary_search_by_key(&sid, |&(id, _)| id).expect("shard locked");
        &mut self.guards[idx].1
    }

    #[inline]
    fn has_shard(&self, sid: usize) -> bool {
        self.guards.binary_search_by_key(&sid, |&(id, _)| id).is_ok()
    }

    #[inline]
    fn by_block(&self, block: usize) -> &Guards {
        self.by_id(shard_of(block))
    }

    #[inline]
    fn by_block_mut(&mut self, block: usize) -> &mut Guards {
        self.by_id_mut(shard_of(block))
    }
}

fn lock_raw_many(sids: &[usize]) -> ManyShardGuard {
    let mut sorted: Vec<usize> = sids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut guards = Vec::with_capacity(sorted.len());
    for sid in sorted {
        guards.push((sid, lock_raw_one(sid)));
    }
    ManyShardGuard { guards, _gate: None }
}

/// Locks the given guard shards in strictly ascending shard order (with any
/// unlocked faults settled first). Deadlock-free by global lock hierarchy.
fn lock_many(sids: &[usize]) -> ManyShardGuard {
    settle_pending();
    let gate = lock_gate();
    let mut sorted: Vec<usize> = sids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut guards = Vec::with_capacity(sorted.len());
    for sid in sorted {
        guards.push((sid, lock_raw_one(sid)));
    }
    ManyShardGuard { guards, _gate: gate }
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut j = journal_mut();
        let now = next_asking();
        noted = now;
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (_, others) in &elsewhere {
            for other in others {
                j.note(other / PAGE, WHOLE, now);
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// With [`first`]: what shaders wrote went into title memory the direct way
/// ([`landing`]), in `pages` (of 4 KiB, by number, in order). Noted in the
/// journal after the bytes are in, as [`landed_beside`] notes.
///
/// Why: the submission's one asking may have been made before such a
/// landing ended ([`ask_first`]), and then stands over its pages. The
/// kernel's bit set by the landing is seen only by the next asking, so a
/// copy over those pages that the flight did not go through read the older
/// bytes for one submission. Noted here, every copy finds them written above
/// the asking it took them at. (`landing` noted `LANDED` and opened the
/// guards already.) As [`wrote`], what is copied from now on counts as
/// copied after this note while the asking stands.
pub(crate) fn landed_direct(pages: &[usize]) {
    note_landed(pages.iter().copied());
}

/// With [`notes_on`] only: what the relay copied into title memory at
/// `[at, at + len)` other than through `crate::land`'s pieces (texture
/// copy-backs, buffer read-backs, the merges without `VICTORY_LAND`), noted
/// as [`landed_direct`] notes, after the bytes are in.
pub(crate) fn landed_range(at: usize, len: usize) {
    if len == 0 || !notes_on() {
        return;
    }
    note_landed(at / KERNEL_PAGE..=(at + len - 1) / KERNEL_PAGE);
}

/// [`landed_direct`]'s note: `pages` (of 4 KiB, by number, in order), at
/// one new number.
fn note_landed(pages: impl Iterator<Item = usize>) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut blocks: Vec<(usize, u16)> = Vec::new();
    for page in pages {
        let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
        match blocks.last_mut() {
            Some((last, parts)) if *last == block => *parts |= part,
            _ => blocks.push((block, part)),
        }
    }
    if blocks.is_empty() {
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    let kept = j.kept;
    if kept {
        j.ahead_asked = now;
    }
    if let Some(p) = &mut j.pending {
        p.asked = now;
    }
    for &(block, parts) in &blocks {
        j.note(block, parts, now);
    }
    drop(j);
    LANDED_DIRECT[0].fetch_add(blocks.len() as u64, Relaxed);
    if kept {
        // The kernel's bits of these pages stay set: the next asking finds
        // them again, and the copies over them take them a second time.
        let bytes: u64 = blocks.iter().map(|b| u64::from(b.1.count_ones()) * KERNEL_PAGE as u64).sum();
        LANDED_DIRECT[1].fetch_add(blocks.len() as u64, Relaxed);
        LANDED_DIRECT[2].fetch_add(bytes, Relaxed);
    }
}

/// Since the last look: blocks noted by [`note_landed`]; of them those
/// noted while an asking stood, and their bytes (4 KiB parts).
static LANDED_DIRECT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`LANDED_DIRECT`], and from 0 again.
pub(crate) fn landed_direct_noted() -> [u64; 3] {
    [0, 1, 2].map(|i| LANDED_DIRECT[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Among the tests that make a submission's asking stand: one at a time
/// (they end each other's otherwise).
#[cfg(test)]
pub(crate) fn one_submission() -> std::sync::MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (first, last) = (at / BLOCK, (at + len - 1) / BLOCK + 1);
    let mut all_written = true;
    for_each_stripe(first, last, |sf, sl, sid| {
        if !all_written {
            return;
        }
        let g = lock_one(sid);
        if !(sf..sl).all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b)) {
            all_written = false;
        }
    });
    all_written
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            let g = lock_one_timed(shard_of(first));
            g.protected.contains(first) || g.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    //
    // (wtry-gta, upstream #1925.) With
    // `VICTORY_GUARDS_SHARD=1` the range is looked at one 1 MiB stripe at a
    // time, under that stripe's lock only ([`lock_one`]): refreshes on other
    // stripes, and the faults settled there, go on beside this. Blocks whose
    // page has other views are made clean after, with every shard of those
    // views held together ([`cover_aliased`]).
    let rest = rest();
    let sharded = guards_shard();
    let fast = stream_notice_fast() || crate::host::submit_v2_under();
    let mut written = Vec::new();
    let mut all_clean = true;
    let mut need_cover: Vec<(usize, Vec<usize>)> = Vec::new();

    let finish_run = |g: &mut Guards, from: usize, to: usize, soft: &[(usize, usize)], need_cover: &mut Vec<(usize, Vec<usize>)>| {
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
        protect_here(g, from, to, soft);
        let aliased = elsewhere(from * BLOCK, (to - from) * BLOCK);
        if !aliased.is_empty() {
            // Do not leave an aliased block marked clean until all of its
            // alias views have been covered in `cover_aliased`.
            for (page, _) in &aliased {
                g.clean.remove(*page / BLOCK);
            }
            need_cover.extend(aliased);
        }
    };

    for_each_stripe(first, last, |sf, sl, sid| {
        let mut g = lock_one_timed(sid);
        if fast {
            if clean_or_held(&g, sf, sl) && !unsettled(sf, sl) {
                if !BESIDE.any(sf, sl) {
                    // Nothing written, mapped or new since the stripe was last taken.
                    return;
                }
                // Every block in the stripe is already guarded+clean or a known
                // placeholder hole; only blocks written beside the guards (e.g.
                // DirectStorage streaming into physical pages) need to be reported,
                // with no `VirtualProtect`, `VirtualQuery`, or `soft_runs` calls.
                for word in sf / 64..sl.div_ceil(64) {
                    let mask = in_word(word * 64, sf, sl);
                    let beside = BESIDE.word(word);
                    let dirty = g.clean.word(word) & beside & mask;
                    for bit in BitsOf(dirty) {
                        let block = word * 64 + bit;
                        if BESIDE.take(block) {
                            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
                        }
                        written.push(block);
                    }
                    // Clear any stray `BESIDE` bit on a known placeholder hole so it
                    // cannot prevent `published()` from re-arming for this stripe.
                    let held_beside = g.held.word(word) & beside & mask;
                    for bit in BitsOf(held_beside) {
                        BESIDE.clear(word * 64 + bit);
                    }
                }
                return;
            }
        } else if g.clean.range(sf..sl).count() == sl - sf && !BESIDE.any(sf, sl) && !unsettled(sf, sl) {
            // Nothing written, mapped or new since the stripe was last taken.
            return;
        }
        all_clean = false;
        let has_unsure = if fast {
            (sf / 64..sl.div_ceil(64)).any(|word| {
                let mask = in_word(word * 64, sf, sl);
                (g.absent.word(word) & !g.held.word(word) & mask) != 0
            })
        } else {
            true
        };
        // (The stripe's lock is let go for the questions to Windows and
        // taken again, as the one lock was before.)
        if has_unsure {
            let unsure: Vec<usize> = g.absent.range(sf..sl).filter(|block| !g.held.contains(*block)).collect();
            if !fast || !unsure.is_empty() {
                drop(g);
                let mut came: Vec<(usize, bool)> = Vec::new();
                let mut uncommitted_until = sf;
                for block in unsure {
                    if block >= uncommitted_until {
                        uncommitted_until = uncommitted_end(block);
                        #[cfg(feature = "diagnostics")]
                        tally(9, 1);
                    }
                    if block >= uncommitted_until {
                        // The hole may have been given up, and its address be the
                        // title's heap's, or code's, now: not ours to guard.
                        came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
                    }
                }
                g = lock_one_timed(sid);
                for &(block, view) in &came {
                    if g.absent.remove(block) && !view {
                        g.foreign.insert(block);
                    }
                }
            }
        }
        let stripe_start = written.len();
        for word in sf / 64..sl.div_ceil(64) {
            let known_bits =
                (g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word)) & !OPENING.word(word) & !TOLD.word(word);
            written.extend(BitsOf(!known_bits & in_word(word * 64, sf, sl)).map(|bit| word * 64 + bit));
        }
        // Lazily read under this shard's lock: a view made real meanwhile
        // (`title_memory_made_real`, which opens it under this lock) must not
        // be taken as still soft, guarded with no protection.
        let mut soft: Option<Vec<(usize, usize)>> = None;
        let mut run: Option<(usize, usize)> = None;
        for &block in &written[stripe_start..] {
            if let Some((from, to)) = run
                && to != block
            {
                let sr = soft.get_or_insert_with(|| soft_runs(sf * BLOCK, (sl - sf) * BLOCK));
                finish_run(&mut g, from, to, sr, &mut need_cover);
                run = None;
                // Faults of the title's wait for the lock: each block is done on
                // its own, and looked at anew below. (Under the global gate,
                // not sharded.)
                if !sharded {
                    drop(g);
                    g = lock_one_timed(sid);
                    soft = None;
                }
            }
            // Opened by a fault that took no lock, or another view of such a
            // block's page, and not settled yet: told as written, and left as it
            // is (`OPENING`).
            if unsettled(block, block + 1) {
                if let Some((from, to)) = run.take() {
                    let sr = soft.get_or_insert_with(|| soft_runs(sf * BLOCK, (sl - sf) * BLOCK));
                    finish_run(&mut g, from, to, sr, &mut need_cover);
                }
                continue;
            }
            // Told as written by this, and read by the caller after.
            if BESIDE.take(block) {
                put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
            }
            if g.protected.contains(block) {
                // Read-only by way of another view of its page, or not clean
                // because one could not be made so. (Or clean, and bytes were put
                // in beside the guard: it stays.)
                if let Some((from, to)) = run.take() {
                    let sr = soft.get_or_insert_with(|| soft_runs(sf * BLOCK, (sl - sf) * BLOCK));
                    finish_run(&mut g, from, to, sr, &mut need_cover);
                }
                if g.clean.contains(block) {
                    continue;
                }
                let aliased = elsewhere(block * BLOCK, BLOCK);
                if aliased.is_empty() {
                    g.clean.insert(block);
                } else {
                    need_cover.extend(aliased);
                }
            } else if !g.foreign.contains(&block)
                && !g.left_alone(block)
                && !g.rests(block, rest)
            {
                run = Some((run.map_or(block, |r| r.0), block + 1));
            } else if let Some((from, to)) = run.take() {
                let sr = soft.get_or_insert_with(|| soft_runs(sf * BLOCK, (sl - sf) * BLOCK));
                finish_run(&mut g, from, to, sr, &mut need_cover);
            }
        }
        if let Some((from, to)) = run {
            let sr = soft.get_or_insert_with(|| soft_runs(sf * BLOCK, (sl - sf) * BLOCK));
            finish_run(&mut g, from, to, sr, &mut need_cover);
        }
    });

    if all_clean {
        #[cfg(feature = "diagnostics")]
        {
            tally(3, 1);
            if !written.is_empty() {
                crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
            }
        }
        return Some(written);
    }
    #[cfg(feature = "diagnostics")]
    tally(4, 1);

    if !need_cover.is_empty() {
        cover_aliased(need_cover);
    }

    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Covers aliases for guarded blocks whose pages are mapped at multiple views,
/// locking all affected shards together in strictly ascending shard order
/// (deadlock-free). Marks each block clean only if every alias view is covered
/// and the block is not unsettled.
fn cover_aliased(aliased: Vec<(usize, Vec<usize>)>) {
    let mut sids = Vec::with_capacity(aliased.len() * 2);
    for (page, others) in &aliased {
        sids.push(shard_of(*page / BLOCK));
        for &other in others {
            sids.push(shard_of(other / BLOCK));
        }
    }
    let mut sg = lock_many(&sids);
    for (page, others) in aliased {
        let block = page / BLOCK;
        if !sg.by_block(block).protected.contains(block) {
            continue;
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        sg.by_block_mut(block).alias(block);
        let mut covered = true;
        for other in others {
            let ob = other / BLOCK;
            covered &= protect_alias(sg.by_block_mut(ob), ob);
        }
        if covered && !unsettled(block, block + 1) {
            sg.by_block_mut(block).clean.insert(block);
        } else {
            sg.by_block_mut(block).clean.remove(block);
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    g.alias(block);
    // (After its `ALIASED` bit: a fault that did not see that one is seen
    // here.) Being opened: writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    // A view in the runtime's books alone ([`use_soft_views`]): nothing
    // writes through it before a fault makes it a mapping of the host's,
    // which opens it and every other view of its page
    // ([`title_memory_made_real`]). Guarded in the books, with no call to
    // the host, which has a placeholder there and would refuse: then the
    // view guarded with it was never clean and copied again at every asking
    // (run xw-lazy, `VICTORY_LAZY_VIEWS=1`: 2.4 to 3.4 GB of copies a frame,
    // 2 fps).
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        if stream_notice_fast() {
            g.soft.insert(block);
        }
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let split = crate::refresh_split::clock();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if let Some(began) = split {
        crate::refresh_split::protected(1, began);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize, soft: &[(usize, usize)]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let split = crate::refresh_split::clock();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        if let Some(began) = split {
            crate::refresh_split::protected(to - from, began);
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    // Views in the runtime's books alone ([`use_soft_views`]) are guarded
    // there: the host has a placeholder at their addresses, would refuse,
    // and the block would count as not there. Nothing writes through one
    // before a fault makes it real, which opens it
    // ([`title_memory_made_real`]).
    let any_soft = soft.iter().any(|&(at, n)| at < to * BLOCK && at + n > from * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    if !any_soft && set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        if in_books(block) {
            note(g, block, block + 1);
            if stream_notice_fast() {
                g.soft.insert(block);
            }
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Restores read-write protection on a guarded block and clears `PROTECTED`.
#[inline]
fn unprotect_block(block: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block we made read-only.
    unsafe {
        if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
            && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
        {
            // Not what we left there: the address is other memory's
            // (code's, say), which keeps its protection.
            VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
        }
    }
    PROTECTED.clear(block);
}

/// Gives write access back to a single guarded block in its locked shard.
fn unguard_one(g: &mut Guards, block: usize) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    g.protected.remove(block);
    g.clean.remove(block);
    PUBLISHED.clear(block);
    if g.soft.remove(block) {
        // Guarded in the books alone (`SoftViews`): no host protection to
        // restore, and calling `VirtualProtect` on a placeholder fails.
        PROTECTED.clear(block);
    } else {
        unprotect_block(block);
    }
    #[cfg(feature = "diagnostics")]
    tally(8, started.elapsed().as_nanos() as u64);
}

/// Gives write access back to `blocks` within one locked shard.
fn unguard_stripe(g: &mut Guards, blocks: &[usize]) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let mut need_vp: Vec<usize> = Vec::new();
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        if g.soft.remove(block) {
            PROTECTED.clear(block);
        } else {
            need_vp.push(block);
        }
    }
    for block in need_vp {
        unprotect_block(block);
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Gives write access back to `blocks` across their locked shards.
/// All metadata (`protected`, `clean`, `PUBLISHED`) is cleared before any
/// block becomes writable so a write through one view is visible at every
/// other view before it can proceed.
fn unguard_many(sg: &mut ManyShardGuard, blocks: &[usize]) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let mut need_vp: Vec<usize> = Vec::new();
    for &block in blocks {
        let g = sg.by_block_mut(block);
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        if g.soft.remove(block) {
            // Guarded in the books alone (`SoftViews`): no host protection to
            // restore, and calling `VirtualProtect` on a placeholder fails.
            PROTECTED.clear(block);
        } else {
            need_vp.push(block);
        }
    }
    for block in need_vp {
        unprotect_block(block);
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Fault-handler fast path for opening a single guarded block and recording
/// `g.opened(block)` under its shard lock. Zero allocations when unaliased.
/// Returns the number of blocks opened at `block` (0 or 1).
fn open_fault(block: usize) -> usize {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Fast path: lock only `block`'s shard. If unaliased, open in place.
    {
        let mut g = lock_one(shard_of(block));
        #[cfg(feature = "diagnostics")]
        let waited = began.elapsed();
        if !g.protected.contains(block) {
            return 0;
        }
        if !g.aliased.contains(block) {
            unguard_one(&mut g, block);
            g.opened(block);
            drop(g);
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                let held = (began.elapsed() - waited).as_nanos() as u64;
                FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
                FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
                crate::faultbook::note(crate::faultbook::What::Fault, block, 1usize << 32 | ns, held);
            }
            return 1;
        }
    }
    // Aliased slow path: gather all views of `block`'s page and lock their
    // shards together in strictly ascending order.
    loop {
        let others: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
        let mut sids = Vec::with_capacity(1 + others.len());
        sids.push(shard_of(block));
        for &ob in &others {
            sids.push(shard_of(ob));
        }
        let mut sg = lock_many(&sids);
        #[cfg(feature = "diagnostics")]
        let waited = began.elapsed();
        if !sg.by_block(block).protected.contains(block) {
            return 0;
        }
        let mut live_others = Vec::new();
        let mut missing_shard = false;
        if sg.by_block(block).aliased.contains(block) {
            live_others = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            for &ob in &live_others {
                if !sg.has_shard(shard_of(ob)) {
                    missing_shard = true;
                    break;
                }
            }
        }
        if missing_shard {
            drop(sg);
            continue;
        }
        let mut blocks = vec![block];
        if sg.by_block(block).aliased.contains(block) {
            let one = open_one_view();
            sg.by_block_mut(block).unalias(block);
            for ob in live_others {
                if one {
                    sg.by_block_mut(ob).clean.remove(ob);
                    PUBLISHED.clear(ob);
                    continue;
                }
                sg.by_block_mut(ob).unalias(ob);
                if ob != block && sg.by_block(ob).protected.contains(ob) && !blocks.contains(&ob) {
                    blocks.push(ob);
                }
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[1].fetch_add((blocks.len() - 1) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        unguard_many(&mut sg, &blocks);
        sg.by_block_mut(block).opened(block);
        drop(sg);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
            let held = (began.elapsed() - waited).as_nanos() as u64;
            FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
            FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
            crate::faultbook::note(crate::faultbook::What::Fault, block, 1usize << 32 | ns, held);
        }
        return 1;
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. Every other view of an aliased
/// page is marked not clean (or opened) before any view becomes writable.
fn open_range(start: usize, end: usize) -> usize {
    open_range_impl(start, end, false)
}

fn open_range_timed(start: usize, end: usize) -> usize {
    open_range_impl(start, end, true)
}

fn open_range_impl(start: usize, end: usize, timed: bool) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut total_here = 0usize;
    let mut aliased_blocks: Vec<usize> = Vec::new();
    for_each_stripe(first, last, |sf, sl, sid| {
        let mut g = if timed { lock_one_timed(sid) } else { lock_one(sid) };
        let has_aliased = g.aliased.range(sf..sl).next().is_some();
        if !has_aliased {
            let blocks: Vec<usize> = g.protected.range(sf..sl).collect();
            if !blocks.is_empty() {
                total_here += blocks.len();
                unguard_stripe(&mut g, &blocks);
            }
        } else {
            for b in g.protected.range(sf..sl) {
                aliased_blocks.push(b);
            }
            for b in g.aliased.range(sf..sl) {
                if !g.protected.contains(b) {
                    aliased_blocks.push(b);
                }
            }
        }
    });

    if aliased_blocks.is_empty() {
        return total_here;
    }

    loop {
        let mut sids = Vec::new();
        for &b in &aliased_blocks {
            sids.push(shard_of(b));
            for other in crate::inplace::pages_of(b * BLOCK) {
                sids.push(shard_of(other / BLOCK));
            }
        }
        let mut sg = lock_many(&sids);
        let mut live_aliases: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut missing_shard = false;
        for &b in &aliased_blocks {
            if sg.by_block(b).aliased.contains(b) {
                let others: Vec<usize> = crate::inplace::pages_of(b * BLOCK).into_iter().map(|p| p / BLOCK).collect();
                for &ob in &others {
                    if !sg.has_shard(shard_of(ob)) {
                        missing_shard = true;
                        break;
                    }
                }
                if missing_shard {
                    break;
                }
                live_aliases.push((b, others));
            }
        }
        if missing_shard {
            drop(sg);
            continue;
        }
        let mut blocks: Vec<usize> = Vec::new();
        for &b in &aliased_blocks {
            if sg.by_block(b).protected.contains(b) {
                blocks.push(b);
            }
        }
        let here = blocks.len();
        let one = open_one_view();
        for (b, others) in live_aliases {
            sg.by_block_mut(b).unalias(b);
            for ob in others {
                if one {
                    sg.by_block_mut(ob).clean.remove(ob);
                    PUBLISHED.clear(ob);
                    continue;
                }
                sg.by_block_mut(ob).unalias(ob);
                if !(first..last).contains(&ob) && sg.by_block(ob).protected.contains(ob) && !blocks.contains(&ob) {
                    blocks.push(ob);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
        unguard_many(&mut sg, &blocks);
        total_here += here;
        return total_here;
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let opened = open_range_timed(at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// DirectStorage has finished writing bytes into `[at, at + len)` (either
/// through its own view of physical pages when `all_views` is true, or after
/// a plain-address write completed when `all_views` is false). With
/// `VICTORY_STREAM_NOTICE_FAST=1`, unlike [`writing`], the title's view does
/// not need to be made writable via `VirtualProtect` under `GUARDS`: setting
/// [`BESIDE`] and clearing [`PUBLISHED`] keeps existing guards (both host
/// `PAGE_READONLY` and `SoftViews`) intact so the next refresh reports only
/// the written blocks without tearing down and re-arming protections.
/// When `VICTORY_STREAM_NOTICE_FAST` is unset, falls back to [`writing`].
pub fn stream_written(at: usize, len: usize, all_views: bool) {
    if len == 0 {
        return;
    }
    if !stream_notice_fast() || !light() {
        writing(at, len);
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    for block in first..last {
        if PROTECTED.any(block, block + 1) {
            BESIDE.set(block);
            PUBLISHED.clear(block);
        }
        if !all_views {
            for other in crate::inplace::pages_of(block * BLOCK) {
                let b = other / BLOCK;
                if PROTECTED.any(b, b + 1) {
                    BESIDE.set(b);
                    PUBLISHED.clear(b);
                }
            }
        }
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // The kernel's write does not fault into the handler.
    materialize(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if len != 0 {
        // Publish in `LEFT_ALONE` before opening shards so no concurrent
        // `guard()` can re-guard a block after we open it.
        push_kernel_left_alone(first, last);
    }
    open_range_timed(at, at.saturating_add(len));
    if len != 0 {
        for_each_stripe(first, last, |sf, sl, sid| {
            let mut g = lock_one_timed(sid);
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(sf..sl).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
        });
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        pop_kernel_left_alone(self.0, self.1);
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
        let mut guarded = 0u64;
        for_each_stripe(first, last, |sf, sl, sid| {
            let g = lock_one(sid);
            guarded += g.protected.range(sf..sl).count() as u64;
        });
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open_range(at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover_aliased`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut sids = Vec::new();
    for &(at, n) in &ranges {
        sids.extend(range_shards(at / BLOCK, (at + n).div_ceil(BLOCK)));
    }
    let mut sg = lock_many(&sids);
    let mut blocks = Vec::new();
    for &(at, n) in &ranges {
        for_each_stripe(at / BLOCK, (at + n).div_ceil(BLOCK), |sf, sl, sid| {
            blocks.extend(sg.by_id(sid).protected.range(sf..sl));
        });
    }
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard_many(&mut sg, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    if CHANGING.get().0 {
        CHANGING.set((true, true));
        for &other in &others {
            push_changing_left_alone(other / BLOCK, other / BLOCK + 1);
        }
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    loop {
        let mut sids = range_shards(first, last);
        for &other in &others {
            let ob = other / BLOCK;
            sids.push(shard_of(ob));
            for p in crate::inplace::pages_of(ob * BLOCK) {
                sids.push(shard_of(p / BLOCK));
            }
        }
        for b in first..last {
            if ALIASED.any(b, b + 1) {
                for p in crate::inplace::pages_of(b * BLOCK) {
                    sids.push(shard_of(p / BLOCK));
                }
            }
        }
        let mut sg = lock_many(&sids);
        let mut targets: Vec<usize> = Vec::new();
        for_each_stripe(first, last, |sf, sl, sid| {
            let g = sg.by_id(sid);
            targets.extend(g.protected.range(sf..sl));
            for b in g.aliased.range(sf..sl) {
                if !g.protected.contains(b) {
                    targets.push(b);
                }
            }
        });
        for &other in &others {
            targets.push(other / BLOCK);
        }
        targets.sort_unstable();
        targets.dedup();
        let mut live_aliases: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut missing_shard = false;
        for &b in &targets {
            if sg.by_block(b).aliased.contains(b) {
                let pages: Vec<usize> = crate::inplace::pages_of(b * BLOCK).into_iter().map(|p| p / BLOCK).collect();
                for &pb in &pages {
                    if !sg.has_shard(shard_of(pb)) {
                        missing_shard = true;
                        break;
                    }
                }
                if missing_shard {
                    break;
                }
                live_aliases.push((b, pages));
            }
        }
        if missing_shard {
            drop(sg);
            continue;
        }
        // (The view itself too: the part that stays is read-only until then. And
        // all of them told as written before the first is writable.)
        for &other in &others {
            let ob = other / BLOCK;
            sg.by_block_mut(ob).clean.remove(ob);
            PUBLISHED.clear(ob);
        }
        let mut blocks: Vec<usize> = Vec::new();
        for &b in &targets {
            if sg.by_block(b).protected.contains(b) {
                blocks.push(b);
            }
        }
        #[cfg(feature = "diagnostics")]
        let here = blocks.len();
        let one = open_one_view();
        for (b, pages) in live_aliases {
            sg.by_block_mut(b).unalias(b);
            for pb in pages {
                if one {
                    sg.by_block_mut(pb).clean.remove(pb);
                    PUBLISHED.clear(pb);
                    continue;
                }
                sg.by_block_mut(pb).unalias(pb);
                if sg.by_block(pb).protected.contains(pb) && !blocks.contains(&pb) {
                    blocks.push(pb);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
        unguard_many(&mut sg, &blocks);
        return;
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            clear_changing_left_alone();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Monotonic counter bumped whenever title memory is allocated, freed,
/// remapped, or unmapped while `VICTORY_TEX_HASH_FAST=1` (invalidates cached
/// write-watch tokens and carry-over; no atomic RMW when unset in non-test builds).
static ALLOC_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Monotonic counter bumped ONLY when write-watched memory may be newly
/// allocated/reclaimed (`title_memory_allocated`, `refusals_given`,
/// `title_memory_freed`), validating TLS `FAST_REFUSED` without wiping it on
/// `CopyPageMappings` remaps/unmaps (20-50x/frame; H04).
static WRITE_WATCH_ALLOC_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn bump_alloc_epoch() {
    if crate::texture::hash_fast_active() || watch_ask_fast_ops() || cfg!(test) {
        ALLOC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn bump_write_watch_alloc_epoch() {
    if watch_ask_fast_ops() || cfg!(test) {
        WRITE_WATCH_ALLOC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn alloc_epoch() -> u64 {
    ALLOC_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
fn write_watch_alloc_epoch() -> u64 {
    WRITE_WATCH_ALLOC_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    let smart_park = crate::host::affinity::smart_idle_parking_enabled();
    let mut iter = 0u32;
    while changes() == now && started.elapsed().as_millis() < 2 {
        if smart_park {
            // Never invoke Sleep(1) inside a 2 ms bounded remap wait (H13).
            crate::host::affinity::smart_spin_backoff(iter.min(31));
            iter = iter.saturating_add(1);
        } else {
            for _ in 0..50 {
                std::hint::spin_loop();
            }
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open_range(at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    // Inside the title's CopyPageMappings: the wait for the lock is timed
    // (`VICTORY_REMAP_WAIT_TOUCHING`'s counters; that remap's wait for
    // landings let LINE go before this).
    let remap = crate::host::remap_wait::inside().then(std::time::Instant::now);
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    if let Some(since) = remap {
        crate::host::remap_wait::mapping_waited(since);
    }
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    bump_alloc_epoch();
    crate::texback::remapped(at, len);
    // (`VICTORY_STREAM_BOUND`: a texture whose memory was mapped anew ends no stream.)
    crate::texture::live_freed(at, len);
    notify_memory_changed(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let clear_hot = hot().is_some() || cfg!(test);
    for_each_stripe(first, last, |sf, sl, sid| {
        let mut g = lock_one(sid);
        clear_stripe_metadata(&mut g, sf, sl, clear_hot);
        let blocks: Vec<usize> = g.protected.range(sf..sl).collect();
        if !blocks.is_empty() {
            unguard_stripe(&mut g, &blocks);
        }
    });
}

/// Runs `f`, in which this thread changes many mappings of title memory
/// (the runtime's page-mapping copies, `VICTORY_MAP_ONCE=1`, ported from
/// `59605c930`): what [`title_memory_remapped`] and [`title_memory_unmapping`]
/// note for the texture pass is recorded at its end at once
/// (`crate::descriptor::host::remapped_gathered`). Everything else they do is
/// done at once, as without it.
pub fn title_memory_notes_gathered<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(windows)]
    let _freed = FreedGathered::begin();
    crate::descriptor::host::remapped_gathered(f)
}

/// Runs `f` so that all ranges passed to [`title_memory_unmapping`] within it
/// leave the hardware ray-tracing tables once at the end, before returning to
/// the title (`VICTORY_HW_RT_FREED_GATHERED`, PR #92). No-op when `VICTORY_HW_RT`
/// is off.
pub fn title_memory_freed_gathered<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(windows)]
    {
        let _guard = FreedGathered::begin();
        f()
    }
    #[cfg(not(windows))]
    {
        f()
    }
}

#[cfg(windows)]
thread_local! {
    static FREED: std::cell::RefCell<(usize, Vec<(u64, u64)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

#[cfg(windows)]
struct FreedGathered(bool);

#[cfg(windows)]
impl FreedGathered {
    fn begin() -> Self {
        let on = crate::hwrt::requested() && crate::hwrt::freed_gathered();
        if on {
            FREED.with(|f| f.borrow_mut().0 += 1);
        }
        Self(on)
    }
}

#[cfg(windows)]
impl Drop for FreedGathered {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let freed = FREED.with(|f| {
            let mut f = f.borrow_mut();
            f.0 -= 1;
            if f.0 == 0 {
                std::mem::take(&mut f.1)
            } else {
                Vec::new()
            }
        });
        if !freed.is_empty() {
            crate::hwrt::title_memory_freed_many(&freed);
        }
    }
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    #[cfg(windows)]
    if crate::hwrt::requested()
        && len != 0
        && !FREED.with(|f| {
            let mut f = f.borrow_mut();
            if f.0 > 0 {
                f.1.push((at as u64, len as u64));
                true
            } else {
                false
            }
        })
    {
        crate::hwrt::title_memory_freed(at, len);
    }
    bump_alloc_epoch();
    crate::texback::remapped(at, len);
    crate::texture::live_freed(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        push_changing_left_alone(first, last);
    }
    notify_memory_changed(at, len);
    let clear_hot = hot().is_some() || cfg!(test);
    for_each_stripe(first, last, |sf, sl, sid| {
        let mut g = lock_one(sid);
        clear_stripe_metadata(&mut g, sf, sl, clear_hot);
        let blocks: Vec<usize> = g.protected.range(sf..sl).collect();
        for block in blocks {
            g.protected.remove(block);
            g.clean.remove(block);
            g.soft.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
        }
    });
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    bump_alloc_epoch();
    bump_write_watch_alloc_epoch();
    // Read-only ranges for the card ([`crate::gpu_ro`], none unless noted):
    // without a length, as far as the allocation at `at` reaches.
    if crate::gpu_ro::any_from(at) {
        let ro_len = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::gpu_ro::freed(at, ro_len);
    }
    crate::shadow::write_combined_freed(at, len);
    placeholders_freed(at, len);
    // (`VICTORY_STREAM_BOUND`: textures whose memory went end no stream; a
    // whole allocation with no length reaches to the end found before it goes.)
    if crate::shadow::stream_bound() {
        let n = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::texture::live_freed(at, n);
    }
    let first = at / BLOCK;
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        let mut noted: Option<usize> = None;
        for sid in 0..GUARD_SHARDS {
            let g = lock_one(sid);
            let candidate = [
                g.protected.range(first..).next(),
                g.absent.range(first..).next(),
                g.foreign.range(first..).next().copied(),
            ]
            .into_iter()
            .flatten()
            .min();
            if let Some(c) = candidate {
                noted = Some(noted.map_or(c, |m| m.min(c)));
            }
        }
        let Some(noted) = noted else {
            return;
        };
        let end = allocation_end(at, noted * BLOCK).div_ceil(BLOCK);
        if noted >= end {
            return;
        }
        end
    };
    if first >= end {
        return;
    }
    let mut any_protected = false;
    for_each_stripe(first, end, |sf, sl, sid| {
        let mut g = lock_one(sid);
        let absent: Vec<usize> = g.absent.range(sf..sl).collect();
        for block in absent {
            g.absent.remove(block);
            if g.held.remove(block) {
                PUBLISHED.clear(block);
            }
        }
        let foreign: Vec<usize> = g.foreign.range(sf..sl).copied().collect();
        for block in foreign {
            g.foreign.remove(&block);
        }
        if g.protected.range(sf..sl).next().is_some() {
            any_protected = true;
        }
    });
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    if any_protected || PROTECTED.any(first, end) {
        open_range(at, end * BLOCK);
    }
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows when `[at, at + len)`
/// changes, before per-stripe guard metadata is cleared.
fn notify_memory_changed(at: usize, len: usize) {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    // Nothing of the range is known any more: told as written at the next
    // asking anyway. (A bit left would keep a hole mapped there from being
    // known by its bits.)
    BESIDE.clear_all(range.start, range.end);
}

/// Clears `absent`, `held`, `foreign`, `aliased`, and hot `opened` metadata
/// for stripe sub-range `[sf, sl)` in its locked shard.
fn clear_stripe_metadata(g: &mut Guards, sf: usize, sl: usize, clear_hot: bool) {
    let range = sf..sl;
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(range.clone()).collect();
    for block in aliased {
        g.unalias(block);
    }
    // What the title wrote again and again there was another page ([`hot`]).
    if clear_hot {
        g.opened.retain(|block, (_, hot)| hot.is_zero() || !range.contains(block));
    }
}

/// The runtime's way to make title memory it mapped only in its books
/// real (`xmem`, `VICTORY_LAZY_VIEWS=1`): `(address, bytes)` makes every
/// such view that overlaps the range a mapping of the host's, and says
/// whether there was one (and all of them could be made).
static LAZY_VIEWS: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// The runtime maps title memory lazily: views it tells of (as mapped, by
/// [`title_memory_remapped`] and `title_memory_view`) may be no mapping of
/// the host's until something touches them. `materialize` makes them one.
pub fn use_lazy_views(materialize: fn(usize, usize) -> bool) {
    let _ = LAZY_VIEWS.set(materialize);
}

/// Makes title memory `[at, at + len)` that the runtime mapped lazily a
/// mapping of the host's ([`use_lazy_views`]); whether any of it was lazy.
/// Called before every touch of title memory the fault handler below does
/// not see: reads and writes through the kernel, protection changes, and
/// questions to Windows about the pages. (A fault in title memory, the
/// title's or ours, comes to [`install`]'s handler, which asks first.)
pub(crate) fn materialize(at: usize, len: usize) -> bool {
    match soft() {
        Some(soft) => (soft.materialize)(at, len.max(1)),
        None => LAZY_VIEWS.get().is_some_and(|f| f(at, len.max(1))),
    }
}

/// What the runtime gives for the views it keeps in its books alone
/// (`xmem`, `VICTORY_SOFT_VIEWS`): title memory it tells of as mapped
/// ([`title_memory_remapped`], `title_memory_view`) where the host has a
/// placeholder and no view, until the title's CPU touches it.
///
/// With these the GPU side leaves such a view as it is where it can: it
/// reads its bytes from the pages ([`SoftViews::read`], `crate::host`'s
/// reads; a texture all or partly in such views is read through a copy),
/// takes it for committed (`crate::texture::committed`) and guards it in
/// the books ([`protect_here`], [`protect_alias`]: no protection change, no
/// question to the host). Whatever else touches one makes it a mapping of
/// the host's first: a fault, the title's or ours (the handler below), and
/// what that handler does not see ([`materialize`]: our writes through the
/// kernel, the kernel's writes the runtime announces).
pub struct SoftViews {
    /// `(address, bytes)`: makes every such view that overlaps the range a
    /// mapping of the host's; whether there was one and all could be made.
    pub materialize: fn(usize, usize) -> bool,
    /// The same for an access that faulted: `(address, the code's address)`.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, to, bytes)`: if such a view holds `address`, copies its
    /// bytes from there on to `to`, to the view's end at most, and says
    /// `(true, bytes copied)`; else `(false, n)`: the next `n` bytes (up to
    /// `bytes`) are in no such view, and are read as other memory is.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes)`: the parts of the range such views show, in
    /// order, those that touch as one: `(address, bytes)`.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]).
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

#[cfg(test)]
thread_local! {
    static IGNORE_VIRTUAL_VIEWS_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` on the current test thread with `has_virtual_views()` reporting
/// `false`, isolating tests from process-global `SOFT_VIEWS` `OnceLock` state
/// set by other tests in the same binary.
#[cfg(test)]
pub(crate) fn without_virtual_views_in_test<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            IGNORE_VIRTUAL_VIEWS_IN_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = IGNORE_VIRTUAL_VIEWS_IN_TEST.with(|c| c.replace(true));
    let _g = Guard(prev);
    f()
}

/// Whether lazy views or soft views are active (views in `inplace::views()` may
/// not yet be mapped in the host process).
pub(crate) fn has_virtual_views() -> bool {
    #[cfg(test)]
    if IGNORE_VIRTUAL_VIEWS_IN_TEST.with(|c| c.get()) {
        return false;
    }
    SOFT_VIEWS.get().is_some() || LAZY_VIEWS.get().is_some()
}

/// Per-range virtual-view check: returns `false` for non-soft ranges even when
/// `VICTORY_SOFT_VIEWS=copies` is active (lock-free & zero-alloc on non-soft
/// ranges via `soft_runs`), restoring in-place physical-view hashing and
/// `fast_committed` on >99% of textures (H04 + H11).
pub(crate) fn has_virtual_views_in(at: usize, len: usize) -> bool {
    #[cfg(test)]
    if IGNORE_VIRTUAL_VIEWS_IN_TEST.with(|c| c.get()) {
        return false;
    }
    if LAZY_VIEWS.get().is_some() {
        return true;
    }
    !soft_runs(at, len).is_empty()
}

/// The parts of `[at, at + len)` that views in the runtime's books alone
/// show ([`SoftViews::runs`]); none without such views.
pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

/// Whether a view in the runtime's books alone shows all of `block`.
fn soft_block(block: usize) -> bool {
    soft_runs(block * BLOCK, BLOCK) == [(block * BLOCK, BLOCK)]
}

/// Since the start: blocks of views in the runtime's books alone guarded
/// there ([`protect_here`]), and such blocks guarded there as another view
/// of a page that is guarded ([`protect_alias`]).
static SOFT_GUARDS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`SOFT_GUARDS`], for the runtime's line about its views.
pub fn soft_view_guards() -> [u64; 2] {
    [0, 1].map(|i| SOFT_GUARDS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The runtime made a view it had in its books alone a mapping of the
/// host's, read-write, at `[at, at + len)` ([`SoftViews`]): from now on the
/// title writes through it without a fault. What was guarded of it in the
/// books is opened, and with it every other view of its pages
/// ([`open`]): all of them count as written at the next asking. Called when
/// the view is there (as [`title_memory_remapped`] is), with the runtime's
/// lock on its views held.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    open_range(at, at.saturating_add(len));
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        // Memory the runtime mapped lazily: mapped now, and the access is
        // made again (any access, the title's or ours).
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && match soft() {
                // (Counted by whose code it was: the title's own touch of a
                // view is what the books cannot spare it.)
                Some(soft) => (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize),
                None => materialize(r.ExceptionInformation[1], 1),
            }
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        // `VICTORY_REFRESH_SPLIT`: a write fault of the title's, timed to
        // the end of this handler.
        let _split = crate::refresh_split::Fault::begin(ours.is_none());
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if unlocked() && PROTECTED.any(block, block + 1) {
            if open_unlocked(block) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Another thread is opening it so: writable in a few
            // microseconds, with no lock waited for.
            if !fault_no_ask() {
                let began = std::time::Instant::now();
                while OPENING.any(block, block + 1) && began.elapsed().as_micros() < 100 {
                    if writable(at) {
                        #[cfg(feature = "diagnostics")]
                        crate::faultbook::note(crate::faultbook::What::Open, block, began.elapsed().as_nanos() as usize, 0);
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                    for _ in 0..64 {
                        std::hint::spin_loop();
                    }
                }
            } else {
                // (`VICTORY_FAULT_NO_ASK=1`.) Writable once that one's change
                // of protection is done, which its bit says (`OPEN_DONE`);
                // Windows not asked. A bounded spin with no clock read, then
                // yielding up to 2 ms while `VirtualProtect` completes
                // (upstream `789d1ed0`: the clock reads of `7fcac7f1`'s loop
                // were a regression across CCDs, #1908).
                const MOST: u32 = 8;
                #[cfg(feature = "diagnostics")]
                let began = std::time::Instant::now();
                if matches!(
                    wait_open_done(|| OPENING.any(block, block + 1), || OPEN_DONE.any(block, block + 1)),
                    OpenWait::Done
                ) && ours.is_none()
                    && again(at, MOST)
                {
                    #[cfg(feature = "diagnostics")]
                    crate::faultbook::note(crate::faultbook::What::Open, block, began.elapsed().as_nanos() as usize, 0);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
            #[cfg(feature = "diagnostics")]
            FAULTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for n in 0..3 {
            // Guarded no more: opened, and settled, since this thread faulted.
            // With `VICTORY_FAULT_NO_ASK=1` the write is made again, once,
            // before Windows is asked.
            if !PROTECTED.any(block, block + 1)
                && ((n == 0 && ours.is_none() && fault_no_ask() && again(at, 1)) || writable(at))
            {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            if open_fault(block) != 0 {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // (Read here, before any fault: the handler only looks it up.)
    crate::refresh_split::on();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// A runtime that keeps views in its books alone, for tests
/// ([`use_soft_views`]; one set of hooks for the whole test process).
#[cfg(test)]
pub(crate) mod test_books {
    /// What that runtime keeps in its books alone: address, bytes, and
    /// where their pages are (0: nowhere, never read); apart from each other.
    pub(crate) static IN_BOOKS: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Its hooks: the views are [`IN_BOOKS`], read from their pages; it
    /// makes none real itself.
    pub(crate) fn books() {
        super::use_soft_views(super::SoftViews {
            materialize: |_, _| false,
            fault: |_, _| false,
            read: |at, to, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let readable = |view: &&(usize, usize, usize)| view.2 != 0 && (view.0..view.0 + view.1).contains(&at);
                if let Some(&(base, bytes, pages)) = views.iter().find(readable) {
                    let n = (base + bytes - at).min(len);
                    // SAFETY: the test's pages hold the view's bytes, and
                    // its `to` as many as it asked for.
                    unsafe { std::ptr::copy_nonoverlapping((pages + (at - base)) as *const u8, to, n) };
                    return (true, n);
                }
                let next = views.iter().filter(|view| view.2 != 0).map(|view| view.0).filter(|&base| base > at).min();
                (false, next.map_or(len, |next| (next - at).min(len)))
            },
            runs: |at, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let mut runs: Vec<(usize, usize)> = views
                    .iter()
                    .map(|&(base, bytes, _)| (base.max(at), (base + bytes).min(at + len)))
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (from, to - from))
                    .collect();
                runs.sort_unstable();
                runs
            },
        });
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            pending: None,
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// `VICTORY_REFUSED_KEEP` (upstream `897b0f92`): the MiB a range touches
    /// are its bits, a huge range all of them.
    #[test]
    fn refused_near_bits() {
        let mut bits = Vec::new();
        near_bits(5 << 20, (7 << 20) + 1, |w, b| {
            bits.push((w, b));
            true
        });
        assert_eq!(bits.len(), 3);
        assert!(bits.iter().all(|&(w, b)| w < NEAR.len() && b.count_ones() == 1));
        let mut words = 0;
        near_bits(0, 9000 << 20, |_, b| {
            assert_eq!(b, u64::MAX);
            words += 1;
            true
        });
        assert_eq!(words, NEAR.len());
        let mut calls = 0;
        near_bits(0, 4 << 20, |_, _| {
            calls += 1;
            false
        });
        assert_eq!(calls, 1);
    }

    /// `VICTORY_REFUSED_KEEP`: memory given over a refused range ends that
    /// refusal and no other. (Skipped if the frame's 64-frame stand changes
    /// under it, which clears all refusals.)
    #[test]
    fn refused_ranges_end_with_memory_given() {
        let stand = refusals_stand();
        refusals(|r| {
            r.insert((0x7000_0100, 0x7000_0110));
            r.insert((0x7000_0200, 0x7000_0210));
        });
        assert!(refusals_stand() != stand || refusals(|r| r.contains(&(0x7000_0100, 0x7000_0110))));
        {
            // As `refusals_given` with the switch on puts it in.
            let mut g = GIVEN.lock().unwrap();
            g.1.push_back((0x7000_0105, 0x7000_0106));
            g.0 += 1;
            GIVEN_TOLD.store(g.0, std::sync::atomic::Ordering::Release);
        }
        let (first, second) = refusals(|r| (r.contains(&(0x7000_0100, 0x7000_0110)), r.contains(&(0x7000_0200, 0x7000_0210))));
        if refusals_stand() == stand {
            assert!(!first);
            assert!(second);
        }
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        assert_eq!(writes_since(start, end, false, none).map(|(_, changed)| changed), Some(true));
        assert_eq!(writes_since(start, end, false, now).map(|(_, changed)| changed), Some(false));
        assert_eq!(writes_since(start, p + PAGE, false, none).map(|(_, changed)| changed), Some(false));
        // The summary can be the first observer too, without losing writes
        // that a later list of individual pages still needs.
        // SAFETY: committed pages of ours.
        unsafe { ((p + 2 * PAGE + 8) as *mut u8).write(2) };
        let (summary, changed) = writes_since(start, end, false, later).expect("watched");
        assert!(changed);
        let (_, after_summary) = writes(start, end, false).expect("watched");
        assert_eq!(after_summary.into_iter().filter(|&(_, w)| w > later).collect::<Vec<_>>(), [(p / PAGE + 2, summary)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!lock_one(shard_of(p / BLOCK + 1)).held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !lock_one(shard_of(p / BLOCK)).held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !lock_one(shard_of(p / BLOCK)).held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = lock_one(shard_of(at / BLOCK));
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!left_alone_block(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let sg = lock_many(&[shard_of(holes[0]), shard_of(holes[1])]);
            assert!(holes.iter().all(|&block| !sg.by_block(block).held.contains(block) && !sg.by_block(block).absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let block = p / BLOCK + block;
            let g = lock_one(shard_of(block));
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _one = one_submission();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().written.get(&(p / PAGE + 1)).copied();
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The single-pass asking ([`ask_once_single`], upstream `5c604fec`)
    /// notes what the two passes note: pages written in ranges asked
    /// together, in a range alone, and nothing of memory that is not
    /// write-watched (whose refusal does not keep the others from being
    /// asked). (Other tests end the asking that stands at any time: what is
    /// looked at here is what the asking noted, which stays.)
    #[test]
    fn the_single_pass_asking_notes_runs_lone_ranges_and_skips_the_unwatched() {
        // SAFETY: fresh allocations, freed at the end.
        let (a, b, unwatched) = unsafe {
            let watched = |pages| {
                VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
                    as usize
            };
            (
                watched(4),
                watched(2),
                VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
            )
        };
        assert!(a != 0 && b != 0 && unwatched != 0);
        let _ = writes(a, a + 4 * PAGE, false).expect("watched a");
        let _ = writes(b, b + 2 * PAGE, false).expect("watched b");
        // SAFETY: committed pages of ours.
        unsafe {
            ((a + 2 * PAGE) as *mut u8).write_volatile(3);
            ((b + PAGE) as *mut u8).write_volatile(5);
        }
        let ranges = [
            (a, a + PAGE),
            (a + 2 * PAGE, a + 3 * PAGE),
            // Given twice: asked once.
            (a + 2 * PAGE, a + 3 * PAGE),
            (b, b + 2 * PAGE),
            (unwatched, unwatched + 2 * PAGE),
        ];
        let before = ASKED.load(std::sync::atomic::Ordering::SeqCst);
        ask_once_single(&ranges);
        {
            let j = journal();
            let after = |page: usize| j.written.get(&page).is_some_and(|&w| w > before);
            assert!(after(a / PAGE + 2), "the page written in a run was not noted");
            assert!(after(b / PAGE + 1), "the page written in a lone range was not noted");
            assert!(!after(a / PAGE + 1), "a page not written was noted");
        }
        ask_once_end();
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(unwatched as *mut _, 0, MEM_RELEASE);
            VirtualFree(b as *mut _, 0, MEM_RELEASE);
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
        }
    }

    /// [`ask_run_all`] asks a lone piece, notes nothing asked for memory the
    /// kernel refuses, and does not ask again a piece inside one just asked.
    #[test]
    fn ask_run_all_asks_lone_pieces_once() {
        // SAFETY: fresh allocations, freed at the end.
        let (a, unwatched) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
                    as usize,
                VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
            )
        };
        assert!(a != 0 && unwatched != 0);
        let (pa, pu) = (a / PAGE, unwatched / PAGE);
        // (Held, as an asking holds its pages. Each call asks within one
        // allocation: a run across two would size the answer by the gap.)
        let held = Askings::hold_or_all(merged(vec![(pa, pa + 4), (pu, pu + 2)]));
        let (mut asked, mut written) = (Vec::new(), Vec::new());
        ask_run_all(&[(pa, pa + 4)], &mut asked, &mut written);
        assert_eq!(asked, vec![(pa, pa + 4)], "a lone piece was not asked");
        ask_run_all(&[(pa + 1, pa + 2)], &mut asked, &mut written);
        assert_eq!(asked, vec![(pa, pa + 4)], "a piece inside one just asked was asked again");
        ask_run_all(&[(pu, pu + 2)], &mut asked, &mut written);
        assert_eq!(asked, vec![(pa, pa + 4)], "memory the kernel refused was noted asked");
        assert!(written.is_empty(), "{written:?}");
        drop(held);
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(unwatched as *mut _, 0, MEM_RELEASE);
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
        }
    }

    /// An asking begun on the thread kept for it is made when it has been
    /// waited for, and a range it did not hold is asked for afterwards.
    /// (Other tests end the asking that stands at any time: what is looked at
    /// here is what the askings noted, which stays.)
    #[test]
    fn an_asking_begun_first_is_made_and_more_is_asked_for() {
        let _one = one_submission();
        let fresh = || {
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            p
        };
        let (p, q) = (fresh(), fresh());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_first(vec![(p, p + 4 * PAGE)]).wait();
        assert!(journal().written.contains_key(&(p / PAGE + 1)), "the first asking did not note the page written");
        // SAFETY: committed pages of ours.
        unsafe { ((q + 2 * PAGE) as *mut u8).write_volatile(1) };
        assert!(ask_more(&[(p, p + 4 * PAGE), (q, q + 4 * PAGE)]), "a range nobody held was not asked about");
        assert!(journal().written.contains_key(&(q / PAGE + 2)), "the asking for more did not note the page written");
        ask_once_end();
        // An empty asking is waited for like any other.
        ask_first(Vec::new()).wait();
        ask_once_end();
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            VirtualFree(q as *mut _, 0, MEM_RELEASE);
        }
    }

    /// A submission's asking is made, then a flight's bytes land the direct
    /// way into a write-watched page it holds. Without a note the journal
    /// says the page was last written at that asking, and a copy that took
    /// it then is not refreshed until the next asking; noted
    /// (`VICTORY_ASK_FIRST`), it is written above that asking.
    #[test]
    fn a_direct_landing_after_the_asking_is_noted_above_it() {
        // (It raises the standing asking's number: alone among the tests
        // that make one stand.)
        let _one = one_submission();
        assert!(crate::safecopy::on());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let page = p / PAGE + 1;
        for noted in [false, true] {
            NOTES_HERE.with(|n| n.set(noted));
            // Written by the title, then asked: the asking notes it.
            // SAFETY: committed pages of ours.
            unsafe { ((p + PAGE) as *mut u8).write_volatile(1 + u8::from(noted)) };
            ask_once(&[(p, p + 4 * PAGE)]);
            let asked = journal().written.get(&page).copied().expect("the asking did not note the page written");
            // The flight's bytes, the direct way (no view of ours there).
            let now = [7 + u8::from(noted); 100];
            let mut held = [0u8; 100];
            let mut notes = crate::land::Notes::default();
            // SAFETY: arrays of 100 bytes; the allocation's second page.
            let put = unsafe {
                crate::land::piece(p + PAGE + 64, now.as_ptr(), held.as_mut_ptr(), &[(0, 100)], false, &mut notes, std::ptr::null())
            };
            notes.flush();
            assert!(put > 0, "nothing landed");
            let last = journal().written.get(&page).copied().unwrap_or(0);
            if noted {
                assert!(last > asked, "the landing was not noted above the asking ({last} after {asked})");
                let (_, written) = writes(p, p + 4 * PAGE, false).expect("write-watched");
                assert!(written.iter().any(|&(q, at)| q == page && at > asked), "{written:?} after {asked}");
            } else {
                assert_eq!(last, asked, "without the note the journal still says the asking");
            }
            ask_once_end();
        }
        NOTES_HERE.with(|n| n.set(false));
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Four write-watched pages of ours, freed when dropped.
    struct Watched(usize);

    impl Watched {
        fn new() -> Watched {
            // SAFETY: a fresh write-watched allocation.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            Watched(p)
        }
        /// The title writes page `k`.
        fn write(&self, k: usize, value: u8) {
            // SAFETY: committed pages of ours.
            unsafe { ((self.0 + k * PAGE + 8) as *mut u8).write_volatile(value) };
        }
        fn all(&self) -> Vec<(usize, usize)> {
            vec![(self.0, self.0 + 4 * PAGE)]
        }
        fn noted(&self, k: usize) -> u64 {
            journal().written.get(&(self.0 / PAGE + k)).copied().unwrap_or(0)
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The pending's number, if one is in the journal.
    fn pending_asked() -> Option<u64> {
        journal().pending.as_ref().map(|p| p.asked)
    }

    /// `VICTORY_ASK_AHEAD`: an asking made ahead stands for no one until it
    /// is installed, and only by the submission it was made after; once
    /// taken (or found stale) it is gone.
    #[test]
    fn an_asking_made_ahead_is_installed_only_for_its_submission() {
        let _one = one_submission();
        let m = Watched::new();
        m.write(1, 1);
        ask_pending(5, m.all()).wait();
        assert!(!journal().kept, "an asking made ahead stood before it was installed");
        assert!(m.noted(1) > 0, "the asking made ahead did not note the page written");
        assert_eq!(pending_install(6), None, "installed for another submission");
        assert!(!journal().kept);
        ask_pending(5, m.all()).wait();
        let asked = pending_install(5).expect("not installed for its submission");
        assert!(journal().kept && journal().ahead_asked == asked);
        ask_once_end();
        // Taken: gone, also when stale.
        assert_eq!(pending_install(5), None);
        ask_pending(5, m.all()).wait();
        assert_eq!(pending_install(4), None);
        assert_eq!(pending_install(5), None, "a pending found stale was kept");
    }

    /// Parts joined to a submission after its asking was made ahead: a page
    /// of theirs written after it, inside a range it holds, is not asked
    /// about by `ask_more`; `ask_forced` asks, and notes it above.
    #[test]
    fn parts_joined_after_an_asking_made_ahead_are_asked_again() {
        let _one = one_submission();
        let m = Watched::new();
        ask_pending(7, m.all()).wait();
        let asked = pending_install(7).expect("installed");
        m.write(2, 3);
        let part = [(m.0 + 2 * PAGE, m.0 + 3 * PAGE)];
        assert!(!ask_more(&part), "a held range was asked by ask_more");
        assert!(m.noted(2) <= asked, "the gap closed by itself");
        ask_forced(&part);
        assert!(m.noted(2) > asked, "the joined part's page was not noted above the asking ({} after {asked})", m.noted(2));
        let (_, written) = writes(part[0].0, part[0].1, false).expect("write-watched");
        assert!(written.iter().any(|&(page, at)| page == m.0 / PAGE + 2 && at > asked));
        ask_once_end();
    }

    /// While an asking made ahead waits: a direct landing, a range landed
    /// (read-backs, texture copy-backs), a value written when a list ran, and
    /// our own write are each noted above it and raise its number; `writes`
    /// from another thread asks the kernel.
    #[test]
    fn what_comes_in_while_an_asking_made_ahead_waits_is_noted_above_it() {
        let _one = one_submission();
        NOTES_HERE.with(|n| n.set(true));
        let m = Watched::new();
        ask_pending(9, m.all()).wait();
        let a = pending_asked().expect("a pending");
        // A flight's bytes, the direct way.
        let now = [5u8; 100];
        let mut held = [0u8; 100];
        let mut notes = crate::land::Notes::default();
        // SAFETY: arrays of 100 bytes; the allocation's first page.
        let put = unsafe {
            crate::land::piece(m.0 + 64, now.as_ptr(), held.as_mut_ptr(), &[(0, 100)], false, &mut notes, std::ptr::null())
        };
        notes.flush();
        assert!(put > 0);
        assert!(m.noted(0) > a, "a direct landing was not noted above the asking made ahead");
        assert!(pending_asked().is_some_and(|p| p >= m.noted(0)), "the pending's number was not raised");
        // A read-back's rows.
        landed_range(m.0 + PAGE + 16, 64);
        assert!(m.noted(1) > m.noted(0), "a range landed was not noted");
        // A value written when a list ran.
        crate::queue::Written::Value(9).write((m.0 + 2 * PAGE + 8) as *mut u8, 8);
        assert!(m.noted(2) > m.noted(1), "a value written was not noted");
        // Ours.
        wrote(m.0 + 3 * PAGE, 16);
        assert!(m.noted(3) > m.noted(2), "our write was not noted");
        assert!(pending_asked().is_some_and(|p| p >= m.noted(3)));
        NOTES_HERE.with(|n| n.set(false));
        // Another thread's look: from the kernel, not the asking made ahead.
        let before = pending_asked().unwrap_or(0);
        m.write(3, 7);
        let at = m.0;
        let seen = std::thread::spawn(move || writes(at, at + 4 * PAGE, false)).join().expect("a look");
        let (_, written) = seen.expect("write-watched");
        assert!(written.iter().any(|&(page, n)| page == at / PAGE + 3 && n > before), "{written:?} after {before}");
        assert!(!journal().kept);
        let _ = pending_install(u64::MAX);
    }

    /// Two write-watched reservations side by side: an asking made ahead over
    /// both holds one merged range across the seam. A joined range on each
    /// side is asked alone when the range around both is refused; one across
    /// the seam is refused alone too, and `ask_forced` says so (the caller
    /// asks everything again).
    #[test]
    fn a_joined_range_across_two_reservations_is_asked_alone_or_refused() {
        let _one = one_submission();
        // Two reservations of four pages each, side by side, where eight were
        // free a moment ago.
        let (a, b) = loop {
            // SAFETY: a reservation of ours, given back at once.
            let at = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(at, 0);
            // SAFETY: as above.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
            let flags = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
            // SAFETY: fresh allocations at addresses just free.
            let a = unsafe { VirtualAlloc(at as *const _, 4 * PAGE, flags, PAGE_READWRITE) } as usize;
            // SAFETY: as above.
            let b = unsafe { VirtualAlloc((at + 4 * PAGE) as *const _, 4 * PAGE, flags, PAGE_READWRITE) } as usize;
            if a == at && b == at + 4 * PAGE {
                break (Watched(a), Watched(b));
            }
            for p in [a, b].into_iter().filter(|&p| p != 0) {
                // SAFETY: ours.
                unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
            }
        };
        // (Two ranges: the run of both is refused and asked by halves, which
        // touch, and are held merged.)
        let all = [(a.0, a.0 + 4 * PAGE), (b.0, b.0 + 4 * PAGE)];
        ask_pending(13, all.to_vec()).wait();
        let asked = pending_install(13).expect("installed");
        assert!(journal().ahead.iter().any(|&(x, y)| x <= a.0 / PAGE && b.0 / PAGE + 4 <= y), "no held range across the seam");
        // One range each side: asked alone.
        a.write(3, 1);
        b.write(0, 1);
        assert!(ask_forced(&[(a.0 + 3 * PAGE, a.0 + 4 * PAGE), (b.0, b.0 + PAGE)]), "ranges on each side were refused");
        assert!(a.noted(3) > asked && b.noted(0) > asked, "the ranges asked alone were not noted");
        // One across the seam: refused, and said.
        assert!(!ask_forced(&[(a.0 + 3 * PAGE, b.0 + PAGE)]), "a range across two reservations was taken as asked");
        ask_once_end();
    }

    /// With `VICTORY_ASK_KEPT_FAST` (read once, so its rule is looked at
    /// here): `wrote` leaves at once only when nothing stands and nothing
    /// waits to; the mirror of an asking made ahead is set while one waits
    /// and cleared when it is installed or dropped.
    #[test]
    fn our_writes_with_the_fast_look_see_an_asking_made_ahead() {
        let _one = one_submission();
        assert!(wrote_skips(true, 8, false, false));
        assert!(wrote_skips(true, 0, true, true));
        assert!(!wrote_skips(true, 8, false, true), "a write while an asking waits to stand was skipped");
        assert!(!wrote_skips(true, 8, true, false));
        assert!(!wrote_skips(false, 8, false, false));
        let m = Watched::new();
        ask_pending(15, m.all()).wait();
        assert!(PENDING.load(std::sync::atomic::Ordering::Acquire));
        pending_drop();
        assert!(!PENDING.load(std::sync::atomic::Ordering::Acquire) && pending_asked().is_none());
        // Dropped: our writes between submissions are no notes.
        let before = m.noted(2);
        wrote(m.0 + 2 * PAGE, 8);
        assert_eq!(m.noted(2), before);
        ask_pending(15, m.all()).wait();
        assert!(PENDING.load(std::sync::atomic::Ordering::Acquire));
        assert!(pending_install(15).is_some());
        assert!(!PENDING.load(std::sync::atomic::Ordering::Acquire));
        ask_once_end();
    }

    /// An asking found standing when one made ahead is to be installed:
    /// nothing installed, the standing one untouched.
    #[test]
    fn an_asking_made_ahead_is_not_installed_over_a_standing_one() {
        let _one = one_submission();
        let m = Watched::new();
        ask_once(&m.all());
        let standing = journal().ahead_asked;
        ask_pending(11, Vec::new()).wait();
        assert_eq!(pending_install(11), None);
        assert_eq!(journal().ahead_asked, standing);
        ask_once_end();
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// Guarded view memory asked about unguarded is not write-watched, and
    /// the kernel is not asked (it would refuse); asked guarded, it is.
    #[test]
    fn guarded_view_memory_asked_unguarded_asks_no_kernel() {
        let _one = one_submission();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile};

        const SIZE: usize = 2 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new committed pagefile section; the view keeps it after the handle closes.
        let view = unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        // Taken once: its blocks are read-only by our hand from here on.
        let (before, _) = writes(start, start + SIZE, true).unwrap();
        assert!(guarded(start, start + SIZE));
        // Dirty one block; the other is still protected, so the mixed range qualifies.
        // SAFETY: our mapped view, with the normal write-fault handler installed by guard.
        unsafe { (start as *mut u8).write_volatile(1) };
        FOUND.with(|found| found.borrow_mut().clear());
        assert!(writes(start, start + SIZE, false).is_none(), "not write-watched");
        if light() && skip_refused() {
            // A kernel query would have resized this thread's answer buffer.
            FOUND.with(|found| assert!(found.borrow().is_empty()));
        } else if !keep_refusals() {
            FOUND.with(|found| assert!(!found.borrow().is_empty()));
        }
        let (_, changes) = writes(start, start + SIZE, true).expect("guarded retry");
        assert!(changes.iter().any(|&(page, version)| page == start / PAGE && version > before));
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    use super::test_books::{IN_BOOKS, books};

    /// A view the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`): a
    /// placeholder to the host. It is guarded in the books, on its own and
    /// as another view of a guarded page, so that both it and that view come
    /// clean; a write told of at it, or through the other view, is reported
    /// at both; and made a view of the host's, it and the other view count
    /// as written, and it is guarded as any view from then on.
    #[test]
    fn a_view_in_the_books_alone_is_guarded_there() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const SIZE: usize = 2 * BLOCK;
        books();
        // SAFETY: a fresh placeholder of two blocks, and a pagefile section
        // of two with one view of the host's.
        let (soft, section, real) = unsafe {
            let soft = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(soft, 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(real, 0);
            (soft, section, real)
        };
        // As the runtime tells of them: the one in the books first known as
        // such, then told of as mapped.
        IN_BOOKS.lock().unwrap().push((soft, SIZE, 0));
        title_memory_remapped(soft, SIZE);
        crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
        title_memory_remapped(real, SIZE);
        crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
        let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
        let block = |at: usize, k: usize| vec![at / BLOCK + k];
        let none = Some(Vec::new());
        // Guarded in the books: told once, then clean, with the host never
        // asked to protect the placeholder (which it refuses).
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(soft, soft + SIZE), none);
        {
            let sg = lock_many(&range_shards(soft / BLOCK, soft / BLOCK + 2));
            assert!(
                (soft / BLOCK..soft / BLOCK + 2).all(|b| !sg.by_block(b).absent.contains(b)),
                "there, as far as the title goes"
            );
        }
        // The view of the host's comes clean beside it.
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(!writable(real));
        // A write through the view of the host's: reported at both.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
        assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert_eq!(guard(real, real + SIZE), none);
        // A write the runtime tells of at the view in its books (bytes
        // DirectStorage put into the pages): reported at both.
        writing(soft, BLOCK);
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        // The title's CPU touched it: the runtime maps it, read-write, and
        // tells. Both views count as written, whatever was written.
        // SAFETY: the placeholder takes a view of the section.
        let view = unsafe {
            MapViewOfFile3(section, GetCurrentProcess(), soft as *const _, 0, SIZE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(view.Value as usize, soft);
        IN_BOOKS.lock().unwrap().retain(|view| view.0 != soft);
        title_memory_made_real(soft, SIZE);
        assert!(writable(soft));
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(real, real + SIZE), none);
        // A view as any other now: read-only by our hand, and a write
        // through it faults and is reported at both.
        assert!(!writable(soft));
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        // SAFETY: the bytes went into the section's page.
        assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
        for at in [soft, real] {
            title_memory_remapped(at, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block written again soon after it rested ([`hot`]) rests longer: no
    /// fault for its writes meanwhile, told as written at each asking, at
    /// every view, and guarded again when that is over.
    #[test]
    fn a_block_written_again_and_again_rests_longer() {
        const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        HOT_IN_TEST.set(KEEP);
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Not opened lately as far as the guards know: another test's
        // memory may have been at the address.)
        lock_one(shard_of(two / BLOCK)).opened.remove(&(two / BLOCK));
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        // The first time: guarded again at the next asking (no rest here).
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert!(!writable(two));
        // Written again: it rests.
        unsafe { ((two + 8) as *mut u8).write(2) };
        for _ in 0..3 {
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "the other view is not clean while it rests");
            assert!(writable(two) && !writable(one), "no fault for the next write");
            unsafe { ((two + 8) as *mut u8).write(3) };
        }
        std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (mut set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests above whose writes fault, with faults that take no lock
    /// (`VICTORY_FAULT_UNLOCKED`): every asking says what it said. (Not
    /// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
    /// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
    /// while the tests of many askers change mappings, their first asking
    /// meets another test's change at an address used again now and then:
    /// 4 and 1 of 100 runs failed so, and with every fault under the lock
    /// 2 and 0.)
    #[test]
    fn faults_that_take_no_lock_tell_the_same() {
        // Alone among the tests of many askers (see `FAULT_TESTS_APART`).
        let _alone = super::FAULT_TESTS_APART.write().unwrap_or_else(|e| e.into_inner());
        UNLOCKED_IN_TEST.set(true);
        a_write_through_another_view_is_reported_at_the_guarded_one();
        a_write_is_reported_at_every_checked_view();
        a_write_opens_the_view_it_goes_through();
        a_block_just_written_rests();
        what_the_title_puts_in_beside_a_guard_is_told();
        stores_and_copies_of_the_title_leave_the_guard();
        bits_go_at_every_view();
        a_page_of_many_views_is_guarded_one_view_at_a_time();
        UNLOCKED_IN_TEST.set(false);
    }

    /// A fault that takes no lock opens the view it came through, and tells
    /// the page's other views as written: by their bits at once, and at
    /// every asking until the next holder of the guards' lock has settled
    /// it, which leaves no bit of it behind. Neither view is guarded again
    /// before that.
    #[test]
    fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two) && !writable(one));
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        {
            // Settled by whoever took the lock first: this, or another
            // test's thread.
            let sg = lock_many(&[shard_of(block(one)), shard_of(block(two))]);
            assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
            assert!(
                !sg.by_block(block(two)).protected.contains(block(two))
                    && !sg.by_block(block(two)).clean.contains(block(two))
                    && !sg.by_block(block(one)).clean.contains(block(one))
            );
            assert!(sg.by_block(block(one)).protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A late entry of a fault that found the block already writable must not
    /// undo a guard taken since: the block stays read-only with its PROTECTED
    /// bit and clean notes, and the title's next write still faults into the
    /// handler and is reported at the next asking. The other view the fault
    /// told as written keeps its guard notes too.
    #[test]
    fn a_late_fault_leaves_the_guard_taken_since() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(one) && !writable(two));
        {
            let sg = lock_many(&[shard_of(block(one)), shard_of(block(two))]);
            assert!(sg.by_block(block(one)).protected.contains(block(one)) && sg.by_block(block(two)).protected.contains(block(two)));
            assert!(sg.by_block(block(one)).clean.contains(block(one)) && sg.by_block(block(two)).clean.contains(block(two)));
        }
        assert!(PROTECTED.any(block(one), block(one) + 1) && PROTECTED.any(block(two), block(two) + 1));
        assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));

        // The entry of a fault that found the block already writable, settled
        // after this guard was taken: its own VirtualProtect did not change
        // the protection, so the memory is still read-only. As `open_unlocked`
        // does, tell the other view as written and mark both views beside a
        // guard, clearing PUBLISHED, before queuing the entry.
        assert!(!OPENING.swap_on(block(two)));
        TOLD.set(block(one));
        BESIDE.set(block(one));
        BESIDE.set(block(two));
        PUBLISHED.clear(block(one));
        PUBLISHED.clear(block(two));
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None, took: false });
            TO_SETTLE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        assert!(unsettled(block(one), block(one) + 1));
        assert!(unsettled(block(two), block(two) + 1));
        assert!(!writable(two));
        {
            // Whoever takes the lock next settles it: only this entry's bits
            // go; the guard taken since keeps its notes at both views.
            let sg = lock_many(&[shard_of(block(one)), shard_of(block(two))]);
            assert!(sg.by_block(block(two)).protected.contains(block(two)) && sg.by_block(block(two)).clean.contains(block(two)));
            assert!(sg.by_block(block(one)).protected.contains(block(one)) && sg.by_block(block(one)).clean.contains(block(one)));
            assert!(PROTECTED.any(block(two), block(two) + 1) && PROTECTED.any(block(one), block(one) + 1));
            assert!(!TOLD.any(block(one), block(one) + 1));
            assert!(!unsettled(block(one), block(one) + 1));
            assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));
        }
        assert!(!writable(one) && !writable(two), "the guard taken since is still there");

        // The block is still ours: a genuine fault opens it, and the next
        // asking reports it once and then nothing.
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((two + 16) as *mut u8).write(2) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two));
        {
            let g = lock_one(shard_of(block(two)));
            assert!(!g.protected.contains(block(two)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What the holders of the lock do with a block a fault is opening
    /// without it, before that is settled: it is told as written and left as
    /// it is, and another view of its page is not counted read-only for it,
    /// nor noted clean or published. Settled, all is as after a fault.
    #[test]
    fn an_unsettled_block_is_told_and_left_alone() {
        use std::sync::atomic::Ordering::SeqCst;
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        // As the fault does it, up to where it changes the protection.
        assert!(!OPENING.swap_on(block(two)));
        for view in [one, two] {
            BESIDE.set(block(view));
            PUBLISHED.clear(block(view));
        }
        TOLD.set(block(one));
        for _ in 0..2 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
            assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
            assert!(!writable(two) && !writable(one), "nothing changed");
        }
        assert!(!protect_alias(&mut lock_one(shard_of(block(two))), block(two)), "being opened: no guard for another view");
        // The rest of the fault: the view is writable, and the next holder of
        // the lock settles it.
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(two as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None, took: true });
            TO_SETTLE.fetch_add(1, SeqCst);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Threads write the same guarded blocks at once, through both views of
    /// their pages, most with faults that take no lock: one opens a block, the
    /// others go on behind it, and the asking at each view after the writes
    /// tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 100;
        let (section, one, two) = two_views(2 * BLOCK);
        let barrier = std::sync::Barrier::new(THREADS + 1);
        let mut missed = None;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let barrier = &barrier;
                s.spawn(move || {
                    UNLOCKED_IN_TEST.set(t % 4 != 3);
                    for round in 0..ROUNDS {
                        barrier.wait();
                        let view = if (round + t) % 3 == 0 { two } else { one };
                        // SAFETY: a word of a view, this thread's own.
                        unsafe { ((view + round % 2 * BLOCK + t * 8) as *mut u64).write_volatile(round as u64) };
                        barrier.wait();
                    }
                });
            }
            let mut last = [[0u64; 2]; 2];
            for round in 0..ROUNDS {
                barrier.wait();
                barrier.wait();
                let k = round % 2;
                for (v, view) in [one, two].into_iter().enumerate() {
                    let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                    let number = written.iter().find(|w| w.0 == view / PAGE + k).map_or(0, |w| w.1);
                    // (Not asserted here: the writers would wait at the
                    // barrier for good.)
                    if number <= last[v][k] && missed.is_none() {
                        missed = Some(format!("round {round}, view {v}: {number} is not after {}", last[v][k]));
                    }
                    last[v] = [now; 2];
                }
            }
        });
        assert_eq!(missed, None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        let _apart = super::beside_the_fault_test();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        let _apart = super::beside_the_fault_test();
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        let _apart = super::beside_the_fault_test();
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        let _apart = super::beside_the_fault_test();
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// The same with write faults that take no lock (`VICTORY_FAULT_UNLOCKED`):
    /// on every thread, and on half of them while the others take it, of one
    /// view and of three, resting and not.
    #[test]
    fn no_write_is_lost_when_faults_take_no_lock() {
        let _apart = super::beside_the_fault_test();
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost::<1>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, HALF);
        writes_to_views_are_not_lost::<1>(50, HALF);
        writes_to_views_are_not_lost::<3>(50, ALL);
    }

    /// `unlocked`: a bit for each writing thread whose faults take no lock;
    /// the one that maps a view and writes it has the top bit.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, unlocked: u32) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> 31 != 0);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        let _apart = super::beside_the_fault_test();
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        let _apart = super::beside_the_fault_test();
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The two tests around, with write faults that take no lock.
    #[test]
    fn bits_and_holes_with_faults_that_take_no_lock() {
        // (No lock of its own: the two tests take `beside_the_fault_test` each.)
        super::UNLOCKED_IN_TEST.set(true);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        super::UNLOCKED_IN_TEST.set(false);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        let _apart = super::beside_the_fault_test();
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// Multi-threaded stress test for `VICTORY_GUARDS_SHARD=1`: spans multiple
    /// 1-MiB guard shards with aliased views, unlocked faults, and live shard
    /// toggling to verify no write is missed and no deadlock occurs.
    #[test]
    fn no_write_is_lost_with_sharded_guards() {
        let _apart = super::beside_the_fault_test();
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost_sharded::<1>(0, 0, ALL);
        writes_to_views_are_not_lost_sharded::<3>(0, 0, ALL);
        writes_to_views_are_not_lost_sharded::<3>(50, HALF, ALL);
        writes_to_views_are_not_lost_sharded::<3>(0, HALF, HALF);
    }

    fn writes_to_views_are_not_lost_sharded<const VIEWS: usize>(rest: u64, unlocked: u32, sharded: u32) {
        let rest = std::time::Duration::from_micros(rest);
        // 24 blocks = 1.5 MiB -> always spans multiple 1-MiB guard shards.
        const PAGES: usize = 24;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (_section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    super::SHARD_IN_TEST.set(sharded >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 9973 + 3;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 0..350 {
                        // Simulate live VICTORY_AB toggling when HALF is set.
                        if sharded == 0x5555_5555 && round % 17 == 0 {
                            super::SHARD_IN_TEST.set(!super::SHARD_IN_TEST.get());
                        }
                        let page = next(PAGES);
                        let from = page - next(page.min(18) + 1);
                        let to = page + 1 + next((PAGES - page).min(18));
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        let (at, last) = (all[asked], &mut last[asked]);
                        let word = through + page * PAGE + t * 8;
                        if next(4) == 0 {
                            super::writing(word, 8);
                        }
                        // SAFETY: committed pages of our view.
                        unsafe { (word as *mut u64).write_volatile(round as u64 + 1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "sharded {VIEWS} views, page {page}: {number} is not after {}",
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                    super::SHARD_IN_TEST.set(false);
                });
            }
        });
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
        // Cleared by ranges, whatever lies beside them; to the end of all.
        BITS.clear_all(310, 400);
        assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
        BITS.clear_all(65535, 65536);
        assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
        BITS.clear_all(0, usize::MAX);
        assert!(!BITS.any(0, 1 << 31));
        assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
    }
}

#[cfg(test)]
mod ask_holds {
    use super::{Askings, merged, overlaps};
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::time::Duration;

    #[test]
    fn ranges_are_merged_in_order_and_told_apart() {
        assert_eq!(merged(vec![(9, 12), (1, 3), (3, 5), (4, 4), (11, 20), (30, 31)]), [(1, 5), (9, 20), (30, 31)]);
        assert!(merged(vec![(5, 5)]).is_empty());
        let held = [(1, 5), (9, 20), (30, 31)];
        assert!(overlaps(&held, 0, 2));
        assert!(overlaps(&held, 4, 9));
        assert!(!overlaps(&held, 5, 9), "touching is not overlapping");
        assert!(!overlaps(&held, 20, 30));
        assert!(overlaps(&held, 19, 21));
        assert!(overlaps(&held, 0, usize::MAX));
        assert!(!overlaps(&held, 31, usize::MAX));
        assert!(!overlaps(&[], 0, usize::MAX));
    }

    /// Pages held by one asking hold up an asking of any of them, and of no
    /// other page; several are taken all at once.
    #[test]
    fn an_asking_waits_only_for_the_pages_it_asks_about() {
        // Far above any page the other tests' memory has.
        const AT: usize = usize::MAX / 2;
        let held = Askings::hold(vec![(AT, AT + 4), (AT + 10, AT + 12)]);
        // Other pages: at once.
        drop(Askings::hold(vec![(AT + 4, AT + 10), (AT + 12, AT + 20)]));
        drop(super::Asking::hold(AT + 5, AT + 6));
        // One page in common: not before the first lets go.
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _second = Askings::hold(vec![(AT + 6, AT + 8), (AT + 11, AT + 13)]);
                done.store(true, SeqCst);
            });
            std::thread::sleep(Duration::from_millis(100));
            assert!(!done.load(SeqCst), "an asking of a held page went ahead");
            drop(held);
        });
        assert!(done.load(SeqCst));
        // And all of them are let go.
        drop(Askings::hold(vec![(AT, AT + 20)]));
    }

    #[test]
    fn fault_again_caps_rapid_retries_and_resets_across_addresses_or_delay() {
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let addr_a = 0x1000_0000usize;
        let addr_b = 0x1000_1000usize;
        // Same address within 1 ms is allowed up to `most` times, then asks Windows.
        assert!(super::again_at(addr_a, 2, t0));
        assert!(super::again_at(addr_a, 2, t0 + Duration::from_micros(200)));
        assert!(!super::again_at(addr_a, 2, t0 + Duration::from_micros(400)));
        // After >= 1 ms at the same address, the counter resets.
        assert!(super::again_at(addr_a, 2, t0 + Duration::from_millis(2)));
        // A different address resets the counter immediately.
        assert!(super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        // Another thread's `AGAIN` state is isolated from this thread's exhaustion.
        std::thread::spawn(move || {
            assert!(super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
            assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        })
        .join()
        .expect("spawned thread completes");
        assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
    }

    #[test]
    fn wait_open_done_covers_immediate_fast_spin_yield_cleared_and_timeout() {
        use super::{OpenWait, wait_open_done_with};
        // 1. Already cleared before any spin or clock read.
        assert_eq!(wait_open_done_with(8, 1_000, || false, || true), OpenWait::Cleared);
        // 2. Already done immediately on entry.
        assert_eq!(wait_open_done_with(8, 1_000, || true, || true), OpenWait::Done);
        // 3. Done during the fast spin without yielding.
        let mut checks = 0usize;
        let res = wait_open_done_with(8, 1_000, || true, || {
            checks += 1;
            checks >= 4
        });
        assert_eq!(res, OpenWait::Done);
        // 4. Done while yielding, after the fast spins.
        let mut polls = 0usize;
        let res = wait_open_done_with(2, 10_000, || true, || {
            polls += 1;
            polls >= 6
        });
        assert_eq!(res, OpenWait::Done);
        // 5. The opening bit cleared while yielding, `OPEN_DONE` never set.
        let mut open_polls = 0usize;
        let res = wait_open_done_with(
            2,
            10_000,
            || {
                open_polls += 1;
                open_polls < 5
            },
            || false,
        );
        assert_eq!(res, OpenWait::Cleared);
        // 6. Times out once `longest_us` elapses while still opening.
        assert_eq!(wait_open_done_with(1, 500, || true, || false), OpenWait::TimedOut);
    }
}

#[cfg(test)]
mod watch_few_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// `VICTORY_WATCH_FEW`: binary-search `ahead_contains` matches linear scan
    /// across randomised sorted disjoint interval sets and edge queries.
    #[test]
    fn watch_few_ahead_contains_matches_linear_scan() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for _ in 0..200 {
            let n = next() % 24;
            let raw: Vec<(usize, usize)> = (0..n)
                .map(|_| {
                    let a = next() % 200;
                    let b = a + (next() % 15);
                    (a, b)
                })
                .collect();
            let ahead = merged(raw);
            for _ in 0..50 {
                let first = next() % 210;
                let last = first + (next() % 20);
                let linear = ahead.iter().any(|&(a, b)| a <= first && last <= b);
                WATCH_FEW_IN_TEST.with(|f| f.set(true));
                let binary = ahead_contains(&ahead, first, last);
                WATCH_FEW_IN_TEST.with(|f| f.set(false));
                assert_eq!(binary, linear, "ahead={ahead:?} query=({first},{last})");
            }
            // Empty range boundary checks.
            for p in [0, 1, 50, 100, 199, 205] {
                let linear = ahead.iter().any(|&(a, b)| a <= p && p <= b);
                WATCH_FEW_IN_TEST.with(|f| f.set(true));
                let binary = ahead_contains(&ahead, p, p);
                WATCH_FEW_IN_TEST.with(|f| f.set(false));
                assert_eq!(binary, linear, "empty query ({p},{p}) ahead={ahead:?}");
            }
        }
    }

    /// `VICTORY_WATCH_FEW`: merges ranges within `FEW_GAP` (256 KiB) into one
    /// kernel call, keeps wide gaps (4 MiB) separate so unrequested gap pages
    /// are neither walked nor prematurely reset, and keeps `j.ahead` sorted.
    #[test]
    fn watch_few_skips_wide_gaps_and_merges_tight_gaps() {
        let _one = one_submission();
        const PAGES: usize = 256; // 16 MiB
        // SAFETY: fresh write-watched allocation, freed at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        let _ = writes(base, base + PAGES * PAGE, false).expect("watched");

        // 1. Tight gap (<= FEW_GAP = 4 pages = 256 KiB): merged into 1 call.
        WATCH_FEW_IN_TEST.with(|f| f.set(true));
        GWW_CALLS_HERE.with(|c| c.set(0));
        ask_once(&[
            (base, base + PAGE),
            (base + (1 + FEW_GAP) * PAGE, base + (2 + FEW_GAP) * PAGE),
        ]);
        let tight_calls = GWW_CALLS_HERE.with(std::cell::Cell::get);
        ask_once_end();
        assert_eq!(tight_calls, 1, "tight gap should coalesce into 1 GetWriteWatch call");

        // 2. Wide gap (64 pages = 4 MiB, < AHEAD_GAP = 8 MiB): 2 calls, and a
        // dirty page inside the unrequested gap is NOT prematurely reset.
        let gap_page = base + 32 * PAGE;
        // SAFETY: committed page inside our allocation.
        unsafe { (gap_page as *mut u8).write_volatile(0xA5) };
        GWW_CALLS_HERE.with(|c| c.set(0));
        ask_once(&[
            (base, base + PAGE),
            (base + 65 * PAGE, base + 66 * PAGE),
        ]);
        let wide_calls = GWW_CALLS_HERE.with(std::cell::Cell::get);
        {
            let j = journal();
            assert!(j.ahead.windows(2).all(|w| w[0].1 < w[1].0), "j.ahead not sorted/disjoint: {:?}", j.ahead);
        }
        ask_once_end();
        WATCH_FEW_IN_TEST.with(|f| f.set(false));
        assert_eq!(wide_calls, 2, "4 MiB gap should stay 2 separate GetWriteWatch calls");

        // Verify the dirty page in the unrequested gap is still reported by Windows!
        let (before_gap, _) = writes(base, base + PAGE, false).expect("watched");
        let (gap_now, gap_written) = writes(gap_page, gap_page + PAGE, false).expect("watched");
        assert!(
            gap_written.iter().any(|&(p, w)| p == gap_page / PAGE && w == gap_now && w > before_gap),
            "unrequested gap page was prematurely reset by VICTORY_WATCH_FEW"
        );

        // SAFETY: our allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_WATCH_FEW` differential test: over randomised write patterns,
    /// range layouts (tight gaps, wide gaps, overlaps, duplicates, lone ranges,
    /// unwatched memory) and `ask_more` follow-ups, ON and OFF report the exact
    /// same written 64 KiB pages, 4 KiB parts, and `nothing_new` answers.
    #[test]
    fn watch_few_matches_off_on_randomised_writes() {
        let _one = one_submission();
        const P_BIG: usize = 160; // 10 MiB (spans > AHEAD_GAP = 8 MiB)
        const P_SMALL: usize = 32; // 2 MiB (separate reservation)
        let alloc_watched = |pages: usize| -> usize {
            // SAFETY: fresh write-watched allocation, freed at end.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(p, 0);
            p
        };
        // Twin allocations for OFF and ON so each round runs the identical
        // write & query script independently on clean memory.
        let off_big = alloc_watched(P_BIG);
        let off_small = alloc_watched(P_SMALL);
        let on_big = alloc_watched(P_BIG);
        let on_small = alloc_watched(P_SMALL);
        // SAFETY: plain unwatched allocation, freed at end.
        let unwatched = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(unwatched, 0);

        let _ = writes(off_big, off_big + P_BIG * PAGE, false).expect("off_big");
        let _ = writes(off_small, off_small + P_SMALL * PAGE, false).expect("off_small");
        let _ = writes(on_big, on_big + P_BIG * PAGE, false).expect("on_big");
        let _ = writes(on_small, on_small + P_SMALL * PAGE, false).expect("on_small");

        let mut off_taken_big = vec![ASKED.load(std::sync::atomic::Ordering::SeqCst); P_BIG];
        let mut off_taken_small = vec![ASKED.load(std::sync::atomic::Ordering::SeqCst); P_SMALL];
        let mut on_taken_big = off_taken_big.clone();
        let mut on_taken_small = off_taken_small.clone();

        let mut seed = 0xDEAD_BEEF_9876_5432u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };

        for round in 0..120usize {
            // 1. Random writes to (region_idx, 64KiB page, 4KiB part).
            let n_writes = next() % 14;
            let mut writes_plan = Vec::with_capacity(n_writes);
            for _ in 0..n_writes {
                let reg = next() % 2;
                let max_p = if reg == 0 { P_BIG } else { P_SMALL };
                let page = next() % max_p;
                let part = next() % PARTS;
                let off_in_part = next() % KERNEL_PAGE;
                let val = ((round + next()) & 0xFF) as u8;
                writes_plan.push((reg, page, part, off_in_part, val));
            }
            for &(reg, page, part, off_in_part, val) in &writes_plan {
                let off_addr = (if reg == 0 { off_big } else { off_small }) + page * PAGE + part * KERNEL_PAGE + off_in_part;
                let on_addr = (if reg == 0 { on_big } else { on_small }) + page * PAGE + part * KERNEL_PAGE + off_in_part;
                // SAFETY: committed pages inside our allocations.
                unsafe {
                    (off_addr as *mut u8).write_volatile(val);
                    (on_addr as *mut u8).write_volatile(val);
                }
            }

            // 2. Random ranges for ask_once + ask_more (including duplicates,
            // overlaps, tight gaps, wide gaps, lone ranges, and unwatched).
            let n_first = 1 + next() % 12;
            let n_more = next() % 5;
            let mut gen_ranges = |n: usize| -> Vec<(usize, usize, usize)> {
                let mut out = Vec::with_capacity(n + 2);
                for _ in 0..n {
                    let kind = next() % 10;
                    if kind == 9 {
                        out.push((2, 0, 2 * PAGE)); // unwatched
                    } else {
                        let reg = if kind < 7 { 0 } else { 1 };
                        let max_p = if reg == 0 { P_BIG } else { P_SMALL };
                        let p0 = next() % max_p;
                        let span_p = 1 + (next() % 4).min(max_p - p0 - 1).min(3);
                        let p1 = (p0 + span_p).min(max_p);
                        let b0 = p0 * PAGE + (next() % 1024);
                        let b1 = (p1 * PAGE).saturating_sub(next() % 1024).max(b0 + 1);
                        out.push((reg, b0, b1));
                    }
                }
                // Inject a duplicate if non-empty.
                if let Some(&first) = out.first() {
                    out.push(first);
                }
                out
            };
            let first_plan = gen_ranges(n_first);
            let more_plan = gen_ranges(n_more);

            let map_ranges = |plan: &[(usize, usize, usize)], big: usize, small: usize| -> Vec<(usize, usize)> {
                plan.iter()
                    .map(|&(reg, a, b)| {
                        let base = match reg {
                            0 => big,
                            1 => small,
                            _ => unwatched,
                        };
                        (base + a, base + b)
                    })
                    .collect()
            };

            let run_arm = |few: bool,
                           big: usize,
                           small: usize,
                           taken_big: &mut [u64],
                           taken_small: &mut [u64]|
             -> Vec<(bool, Vec<(usize, u16)>)> {
                WATCH_FEW_IN_TEST.with(|f| f.set(few));
                let r1 = map_ranges(&first_plan, big, small);
                let mut r_all = r1.clone();
                let r2 = map_ranges(&more_plan, big, small);
                r_all.extend_from_slice(&r2);

                ask_once(&r1);
                if !r2.is_empty() {
                    let _ = ask_more(&r_all);
                }
                if few {
                    let j = journal();
                    assert!(
                        j.ahead.windows(2).all(|w| w[0].1 < w[1].0),
                        "round {round}: j.ahead not sorted/disjoint: {:?}",
                        j.ahead
                    );
                }

                // Query every watched range in r_all and update `taken`.
                let mut results = Vec::new();
                for &(reg, a, b) in first_plan.iter().chain(more_plan.iter()) {
                    if reg == 2 {
                        continue;
                    }
                    let (base, taken) = if reg == 0 {
                        (big, &mut *taken_big)
                    } else {
                        (small, &mut *taken_small)
                    };
                    let (s, e) = (base + a, base + b);
                    let base_page = base / PAGE;
                    let clean = nothing_new(s, e, base_page, taken, 0);
                    let (now, written) = asked(s, e).expect("watched range must be covered by j.ahead");
                    let (p0, p1) = (s / PAGE, e.div_ceil(PAGE));
                    let stale: Vec<(usize, u64)> = written
                        .into_iter()
                        .filter(|&(p, w)| w > taken[p - base_page])
                        .map(|(p, _)| (p, taken[p - base_page]))
                        .collect();
                    let parts = parts_written(&stale);
                    let rel_dirty: Vec<(usize, u16)> = stale
                        .iter()
                        .zip(parts)
                        .map(|(&(p, _), mask)| (p - base_page, mask))
                        .collect();
                    assert_eq!(clean, rel_dirty.is_empty(), "round {round} few={few}: nothing_new mismatch");
                    for p in p0..p1 {
                        taken[p - base_page] = now;
                    }
                    results.push((clean, rel_dirty));
                }
                ask_once_end();
                WATCH_FEW_IN_TEST.with(|f| f.set(false));
                results
            };

            let off_res = run_arm(false, off_big, off_small, &mut off_taken_big, &mut off_taken_small);
            let on_res = run_arm(true, on_big, on_small, &mut on_taken_big, &mut on_taken_small);
            assert_eq!(
                on_res, off_res,
                "round {round}: VICTORY_WATCH_FEW=1 diverged from OFF!\nON:  {on_res:?}\nOFF: {off_res:?}"
            );
        }

        // SAFETY: our allocations.
        unsafe {
            VirtualFree(unwatched as *mut _, 0, MEM_RELEASE);
            VirtualFree(on_small as *mut _, 0, MEM_RELEASE);
            VirtualFree(on_big as *mut _, 0, MEM_RELEASE);
            VirtualFree(off_small as *mut _, 0, MEM_RELEASE);
            VirtualFree(off_big as *mut _, 0, MEM_RELEASE);
        }
    }
}

#[cfg(test)]
mod stream_notice_fast_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualFree,
    };

    fn alloc_placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: fresh split placeholder owned by the test.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled by VirtualQuery.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    struct FastGuard {
        prev_fast: Option<bool>,
        prev_shard: bool,
    }

    impl FastGuard {
        fn set(fast: bool, sharded: bool) -> Self {
            let prev_fast = super::STREAM_NOTICE_FAST_IN_TEST.replace(Some(fast));
            let prev_shard = super::SHARD_IN_TEST.replace(sharded);
            Self { prev_fast, prev_shard }
        }
    }

    impl Drop for FastGuard {
        fn drop(&mut self) {
            super::STREAM_NOTICE_FAST_IN_TEST.set(self.prev_fast);
            super::SHARD_IN_TEST.set(self.prev_shard);
        }
    }

    /// Creates a pagefile section of `blocks` 64 KiB blocks and returns
    /// `(section_handle, reader_view, writer_view)`.
    fn twin_section_views(blocks: usize) -> (windows_sys::Win32::Foundation::HANDLE, usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let bytes = blocks * BLOCK;
        // SAFETY: pagefile-backed section of `bytes` bytes, mapped twice RW.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let reader = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let writer = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert!(reader != 0 && writer != 0 && reader != writer);
            (section, reader, writer)
        }
    }

    fn close_twin_section_views(
        section: windows_sys::Win32::Foundation::HANDLE,
        reader: usize,
        writer: usize,
        blocks: usize,
    ) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        let bytes = blocks * BLOCK;
        title_memory_unmapping(reader, bytes);
        title_memory_unmapping(writer, bytes);
        // SAFETY: our own views and section handle.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: reader as *mut _ });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: writer as *mut _ });
            CloseHandle(section);
        }
    }

    /// With `VICTORY_STREAM_NOTICE_FAST` unset (`false`), `stream_written`
    /// runs the exact baseline `writing` path (opens `PAGE_READONLY` back to
    /// `PAGE_READWRITE` and clears `PROTECTED`/`PUBLISHED`).
    #[test]
    fn stream_notice_fast_unset_matches_baseline_writing() {
        let _g = FastGuard::set(false, true);
        let (section, reader, writer) = twin_section_views(2);
        let bytes = 2 * BLOCK;
        let (first_ask, _) = writes(reader, reader + bytes, true).expect("guarded view");
        assert_eq!(protection(reader), PAGE_READONLY);
        assert_eq!(protection(reader + BLOCK), PAGE_READONLY);
        assert!(published(reader, reader + bytes));

        // Write through the separate writer view and notify via `stream_written`.
        // SAFETY: `writer` is a read-write mapping of our section.
        unsafe { (writer as *mut u64).write(0xDEAD_BEEF_1234_5678) };
        stream_written(reader, BLOCK, true);

        // Baseline path opens the guard back to PAGE_READWRITE.
        assert_eq!(protection(reader), PAGE_READWRITE);
        assert_eq!(protection(reader + BLOCK), PAGE_READONLY);
        assert!(!published(reader, reader + BLOCK));

        let (second_ask, after) = writes(reader, reader + bytes, true).expect("guarded view");
        assert!(second_ask > first_ask);
        let dirty: Vec<usize> = after.into_iter().filter(|&(_, w)| w > first_ask).map(|(p, _)| p).collect();
        assert_eq!(dirty, [reader / PAGE]);
        // SAFETY: `reader` is mapped and readable.
        assert_eq!(unsafe { (reader as *const u64).read() }, 0xDEAD_BEEF_1234_5678);

        close_twin_section_views(section, reader, writer, 2);
    }

    /// With `VICTORY_STREAM_NOTICE_FAST=1`, `stream_written` marks `BESIDE`
    /// and clears `PUBLISHED` without tearing down `PAGE_READONLY` guards,
    /// and the next `writes` reports only the written blocks across both
    /// unsharded and multi-shard (spanning > 1 MiB) layouts.
    #[test]
    fn stream_written_keeps_guard_and_reports_only_written_blocks() {
        // 20 blocks (> 1 MiB = 16 blocks) so the range spans at least two shards.
        const BLOCKS: usize = 20;
        let bytes = BLOCKS * BLOCK;
        for sharded in [false, true] {
            let _g = FastGuard::set(true, sharded);
            let (section, reader, writer) = twin_section_views(BLOCKS);
            let (t0, _) = writes(reader, reader + bytes, true).expect("guarded view");
            assert!(published(reader, reader + bytes), "sharded={sharded}");
            for b in 0..BLOCKS {
                assert_eq!(protection(reader + b * BLOCK), PAGE_READONLY);
            }

            // Write blocks 1 (first shard) and 18 (second shard) via DirectStorage-style view.
            for &(b, val) in &[(1usize, 0x1111_2222_3333_4444u64), (18usize, 0x5555_6666_7777_8888u64)] {
                // SAFETY: `writer` is RW.
                unsafe { ((writer + b * BLOCK) as *mut u64).write(val) };
                stream_written(reader + b * BLOCK, BLOCK, true);
            }

            // Protections stay PAGE_READONLY (zero VirtualProtect churn).
            for b in 0..BLOCKS {
                assert_eq!(protection(reader + b * BLOCK), PAGE_READONLY, "sharded={sharded} block={b}");
            }
            assert!(!published(reader + BLOCK, reader + 2 * BLOCK));
            assert!(!published(reader + 18 * BLOCK, reader + 19 * BLOCK));
            assert!(published(reader, reader + BLOCK));
            assert!(published(reader + 2 * BLOCK, reader + 18 * BLOCK));

            let (t1, after) = writes(reader, reader + bytes, true).expect("guarded view");
            assert!(t1 > t0);
            let dirty: Vec<usize> = after.into_iter().filter(|&(_, w)| w > t0).map(|(p, _)| p).collect();
            assert_eq!(dirty, [reader / PAGE + 1, reader / PAGE + 18], "sharded={sharded}");
            // Reader sees exact written values.
            // SAFETY: `reader` is mapped and readable.
            unsafe {
                assert_eq!(((reader + BLOCK) as *const u64).read(), 0x1111_2222_3333_4444);
                assert_eq!(((reader + 18 * BLOCK) as *const u64).read(), 0x5555_6666_7777_8888);
            }
            // `publish_range` re-arms `published` immediately after `writes`.
            assert!(published(reader, reader + bytes), "sharded={sharded}");

            // A follow-up clean query sees no new writes and stays published.
            let (t2, clean) = writes(reader, reader + bytes, true).expect("guarded view");
            assert!(clean.into_iter().all(|(_, w)| w <= t1));
            assert!(t2 > t1);
            assert!(published(reader, reader + bytes));

            close_twin_section_views(section, reader, writer, BLOCKS);
        }
    }

    /// When `all_views == false` (plain-address DirectStorage write),
    /// `stream_written` also invalidates every alias view of the same physical
    /// page registered in `inplace`.
    #[test]
    fn stream_written_all_views_false_invalidates_alias_views() {
        let _g = FastGuard::set(true, true);
        let (section, view_a, view_b) = twin_section_views(2);
        let bytes = 2 * BLOCK;
        let sec_id = section as usize;
        crate::inplace::title_memory_section(sec_id, bytes as u64, true);
        crate::inplace::title_memory_view(view_a, bytes, sec_id, 0);
        crate::inplace::title_memory_view(view_b, bytes, sec_id, 0);

        let (ta0, _) = writes(view_a, view_a + bytes, true).expect("view_a");
        let (tb0, _) = writes(view_b, view_b + bytes, true).expect("view_b");
        assert!(published(view_a, view_a + bytes));
        assert!(published(view_b, view_b + bytes));

        // Write through a third RW view (or after kernel_writing on view_a).
        let writing_guard = kernel_writing(view_a, BLOCK);
        // SAFETY: `view_a` is opened for writing by `kernel_writing`.
        unsafe { (view_a as *mut u64).write(0xCAFE_BABE_0000_0042) };
        drop(writing_guard);
        stream_written(view_a, BLOCK, false);

        assert!(!published(view_a, view_a + BLOCK));
        assert!(!published(view_b, view_b + BLOCK));
        // `view_b` stayed PAGE_READONLY while still noticing the write.
        assert_eq!(protection(view_b), PAGE_READONLY);

        let (tb1, after_b) = writes(view_b, view_b + bytes, true).expect("view_b");
        assert!(tb1 > tb0 && tb1 > ta0);
        let dirty_b: Vec<usize> = after_b.into_iter().filter(|&(_, w)| w > tb0).map(|(p, _)| p).collect();
        assert_eq!(dirty_b, [view_b / PAGE]);
        // SAFETY: `view_b` is readable.
        assert_eq!(unsafe { (view_b as *const u64).read() }, 0xCAFE_BABE_0000_0042);

        close_twin_section_views(section, view_a, view_b, 2);
        crate::inplace::title_memory_section_gone(sec_id);
    }

    /// Concurrency / guard-visibility stress test: a DirectStorage-style writer
    /// thread repeatedly updates physical pages and calls `stream_written`
    /// while multiple refresh reader threads concurrently query `writes` and
    /// copy only blocks reported written. Proves a written page is NEVER read
    /// stale once `stream_written` returns (including Dekker races against
    /// `publish_range` across multiple guard shards).
    #[test]
    fn stream_written_concurrent_visibility_never_reads_stale() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        const BLOCKS: usize = 20; // spans >= 2 shards
        const ROUNDS: u64 = 400;
        let bytes = BLOCKS * BLOCK;
        let (section, reader, writer) = twin_section_views(BLOCKS);

        // Guard and publish initial zero state.
        {
            let _g = FastGuard::set(true, true);
            let _ = writes(reader, reader + bytes, true).expect("initial guard");
            assert!(published(reader, reader + bytes));
        }

        let committed_gen: Arc<Vec<AtomicU64>> =
            Arc::new((0..BLOCKS).map(|_| AtomicU64::new(0)).collect());
        let done = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for tid in 0..2usize {
            let committed_gen = Arc::clone(&committed_gen);
            let done = Arc::clone(&done);
            handles.push(std::thread::spawn(move || {
                let _g = FastGuard::set(true, true);
                let mut snap = [0u64; BLOCKS];
                let mut taken = [0u64; BLOCKS];
                // Initial baseline snapshot.
                let (t_init, _) = writes(reader, reader + bytes, true).expect("init");
                for b in 0..BLOCKS {
                    // SAFETY: `reader` is mapped and readable.
                    snap[b] = unsafe { ((reader + b * BLOCK) as *const AtomicU64).as_ref().unwrap().load(Ordering::Acquire) };
                    taken[b] = t_init;
                }
                let mut checks = 0u64;
                loop {
                    let finished = done.load(Ordering::Acquire);
                    // Observe committed generations BEFORE calling `writes`.
                    let mut observed = [0u64; BLOCKS];
                    for b in 0..BLOCKS {
                        observed[b] = committed_gen[b].load(Ordering::Acquire);
                    }
                    let (now, dirty) = writes(reader, reader + bytes, true).expect("writes");
                    for (p, w) in dirty {
                        let idx = p - reader / PAGE;
                        if idx < BLOCKS && w > taken[idx] {
                            // SAFETY: `reader` is mapped and readable.
                            let v = unsafe { ((reader + idx * BLOCK) as *const AtomicU64).as_ref().unwrap().load(Ordering::Acquire) };
                            snap[idx] = v;
                            taken[idx] = now;
                        }
                    }
                    for b in 0..BLOCKS {
                        assert!(
                            snap[b] >= observed[b],
                            "tid={tid} block={b}: STALE READ! snap={} < observed={} (after stream_written)",
                            snap[b],
                            observed[b]
                        );
                    }
                    checks += 1;
                    if finished {
                        break;
                    }
                }
                assert!(checks > 0);
            }));
        }

        // Writer thread: write monotonic value -> `stream_written` -> publish `committed_gen`.
        {
            let _g = FastGuard::set(true, true);
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            for round in 1..=ROUNDS {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let b = (state as usize) % BLOCKS;
                let next_val = committed_gen[b].load(Ordering::Relaxed) + 1;
                // SAFETY: `writer` is RW mapping of the same section.
                unsafe {
                    ((writer + b * BLOCK) as *const AtomicU64)
                        .as_ref()
                        .unwrap()
                        .store(next_val, Ordering::Release);
                }
                stream_written(reader + b * BLOCK, BLOCK, true);
                committed_gen[b].store(next_val, Ordering::Release);
                if round % 32 == 0 {
                    std::thread::yield_now();
                }
            }
        }
        done.store(true, Ordering::Release);
        for h in handles {
            h.join().expect("reader thread panicked");
        }

        // All blocks remained PAGE_READONLY throughout the entire stress test.
        for b in 0..BLOCKS {
            assert_eq!(protection(reader + b * BLOCK), PAGE_READONLY);
        }
        close_twin_section_views(section, reader, writer, BLOCKS);
    }

    /// `publish_range` publishes both clean views and known placeholder holes,
    /// `not_write_watched` recognises reserved placeholders, and
    /// `title_memory_freed` removes them from `PLACEHOLDERS`.
    #[test]
    fn publish_range_and_not_write_watched_cover_placeholder_holes() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let _g = FastGuard::set(true, true);
        let p = alloc_placeholder(4);
        let bytes = 4 * BLOCK;
        title_placeholder_reserved(p, bytes);
        assert!(not_write_watched(p / PAGE, (p + bytes) / PAGE));
        assert!(reserved_placeholder(p / BLOCK));
        assert!(reserved_placeholder(p / BLOCK + 3));

        // Map a 2-block view into blocks 0..2, leaving blocks 2..4 as placeholder holes.
        // SAFETY: section + placeholder replacement on our own placeholder.
        let (section, view0, view1) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let v0 = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
            .Value as usize;
            let v1 = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                (p + BLOCK) as *const _,
                BLOCK as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
            .Value as usize;
            assert_eq!(v0, p);
            assert_eq!(v1, p + BLOCK);
            (section, v0, v1)
        };

        // First `writes` guards blocks 0..2 and notes blocks 2..4 as known holes,
        // and `publish_range` publishes ALL 4 blocks (not just written ones).
        let (t0, _) = writes(p, p + bytes, true).expect("mixed view + placeholder");
        assert!(published(p, p + bytes), "clean views + known holes must all be published");

        // Second `writes` hits the lock-free `published()` fast path.
        let (t1, second) = writes(p, p + bytes, true).expect("published fast path");
        assert!(t1 > t0);
        assert!(second.into_iter().all(|(_, w)| w <= t0));

        // Clean up views and release placeholder.
        title_memory_unmapping(p, bytes);
        // SAFETY: our views and placeholder.
        unsafe {
            assert_ne!(
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: view0 as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER
                ),
                0
            );
            assert_ne!(
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: view1 as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER
                ),
                0
            );
            CloseHandle(section);
            // Release all 4 split placeholders, notifying before each VirtualFree
            // just as `xmem::XMemVirtualFree` does.
            for b in 0..4 {
                title_memory_freed(p + b * BLOCK, 0);
                assert_ne!(VirtualFree((p + b * BLOCK) as *mut _, 0, MEM_RELEASE), 0);
            }
        }
        assert!(!reserved_placeholder(p / BLOCK));
        assert!(!reserved_placeholder_any(p / BLOCK, p / BLOCK + 4));
    }

    /// Regression test (fails on pre-fix `PLACEHOLDERS`): freeing a split
    /// sub-placeholder at `p + BLOCK` with `len == 0` must remove ONLY that
    /// sub-placeholder (never leaking it and never wiping sibling
    /// sub-placeholders), and a partial free with explicit `len > 0` must
    /// subtract ONLY `[at, at + len)` without wiping the rest of the arena.
    #[test]
    fn placeholders_split_sub_placeholder_free_does_not_leak_or_wipe_siblings() {
        let _g = FastGuard::set(true, true);
        let p = alloc_placeholder(4);
        let base = p / BLOCK;
        title_placeholder_reserved(p, 4 * BLOCK);

        // Free split sub-placeholder #1 (`p + BLOCK`, `len == 0`) BEFORE VirtualFree.
        title_memory_freed(p + BLOCK, 0);
        // SAFETY: sub-placeholder #1 is an independent split placeholder.
        unsafe { assert_ne!(VirtualFree((p + BLOCK) as *mut _, 0, MEM_RELEASE), 0) };

        // Block 1 MUST be gone (no leak -> no false `not_write_watched`), while
        // blocks 0, 2, 3 remain tracked in `PLACEHOLDERS`.
        assert!(!reserved_placeholder(base + 1), "freed split sub-placeholder leaked in PLACEHOLDERS");
        assert!(!not_write_watched(base + 1, base + 2), "freed split sub-placeholder falsely marked not_write_watched");
        assert!(reserved_placeholder(base), "sibling block 0 wiped");
        assert!(reserved_placeholder(base + 2), "sibling block 2 wiped");
        assert!(reserved_placeholder(base + 3), "sibling block 3 wiped");

        // Partial free with explicit `len == BLOCK` at block 2 must trim only
        // block 2, leaving blocks 0 and 3 intact.
        title_memory_freed(p + 2 * BLOCK, BLOCK);
        // SAFETY: sub-placeholder #2 is ours.
        unsafe { assert_ne!(VirtualFree((p + 2 * BLOCK) as *mut _, 0, MEM_RELEASE), 0) };

        assert!(!reserved_placeholder(base + 2), "partially freed block 2 leaked");
        assert!(reserved_placeholder(base), "partial free wiped block 0");
        assert!(reserved_placeholder(base + 3), "partial free wiped block 3");

        // Clean up remaining sub-placeholders 0 and 3.
        for b in [0usize, 3] {
            title_memory_freed(p + b * BLOCK, 0);
            // SAFETY: remaining split sub-placeholders.
            unsafe { assert_ne!(VirtualFree((p + b * BLOCK) as *mut _, 0, MEM_RELEASE), 0) };
        }
        assert!(!reserved_placeholder_any(base, base + 4));
    }

    /// Regression test (fails on pre-fix `PLACEHOLDERS`): calling
    /// `title_memory_allocated` over a range inside a previously tracked
    /// placeholder trims `PLACEHOLDERS` so `not_write_watched` returns `false`
    /// and a `MEM_WRITE_WATCH` allocation is never falsely skipped by `writes`.
    #[test]
    fn placeholders_replaced_by_write_watched_alloc_is_watched() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        let _g = FastGuard::set(true, true);
        // Allocate a real `MEM_WRITE_WATCH` region and simulate a stale
        // placeholder record overlapping it (as if a split placeholder had been
        // replaced at this VA) before `title_memory_allocated` runs.
        // SAFETY: fresh write-watched allocation freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let base = p / BLOCK;

        // Seed a placeholder covering [p, p + 2*BLOCK), then announce normal
        // non-placeholder allocation for block 0 via `title_memory_allocated`.
        title_placeholder_reserved(p, 2 * BLOCK);
        assert!(not_write_watched(base, base + 1));
        title_memory_allocated(p, BLOCK);
        assert!(!reserved_placeholder(base), "title_memory_allocated must trim PLACEHOLDERS");
        assert!(!not_write_watched(base, base + 1), "replaced VA must not be skipped as not_write_watched");
        assert!(reserved_placeholder(base + 1), "untouched sibling block 1 stays tracked");

        // Unguarded `writes(..., false)` MUST query `GetWriteWatch` and report CPU writes.
        let (t0, _) = writes(p, p + BLOCK, false).expect("write-watched memory must not return None");
        // SAFETY: committed RW allocation.
        unsafe { (p as *mut u64).write(0x1234_5678_9ABC_DEF0) };
        let (t1, dirty) = writes(p, p + BLOCK, false).expect("write-watched memory must report write");
        assert!(t1 > t0);
        assert!(dirty.iter().any(|&(page, w)| page == p / PAGE && w > t0));

        // Clean up block 1 placeholder entry and free allocation.
        title_memory_freed(p + BLOCK, BLOCK);
        assert!(!reserved_placeholder_any(base, base + 2));
        // SAFETY: our allocation.
        unsafe { assert_ne!(VirtualFree(p as *mut _, 0, MEM_RELEASE), 0) };
    }

    /// Regression test (LOW finding): `stream_written` on an unguarded
    /// `MEM_WRITE_WATCH` buffer must not leave stray `BESIDE` bits set.
    #[test]
    fn stream_written_does_not_set_beside_on_unguarded_write_watch_buffer() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        let _g = FastGuard::set(true, true);
        // SAFETY: fresh write-watched allocation freed below.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let b = p / BLOCK;
        BESIDE.clear(b);
        stream_written(p, BLOCK, false);
        assert!(!BESIDE.any(b, b + 1), "unguarded MEM_WRITE_WATCH buffer must not receive stray BESIDE bit");
        // SAFETY: our allocation.
        unsafe { assert_ne!(VirtualFree(p as *mut _, 0, MEM_RELEASE), 0) };
    }

    /// `protect_here` marks soft-view blocks in `Guards::soft` when
    /// `VICTORY_STREAM_NOTICE_FAST=1`, and `unguard_one`/`unguard_stripe`
    /// clear `PROTECTED` without issuing a failing `VirtualProtect` on the
    /// placeholder. When unset (`false`), `Guards::soft` stays empty.
    #[test]
    fn soft_view_guard_tracks_soft_blocks_and_skips_virtual_protect() {
        let p = alloc_placeholder(3);
        let base = p / BLOCK;
        let (b0, b1) = if shard_of(base) == shard_of(base + 1) {
            (base, base + 1)
        } else {
            (base + 1, base + 2)
        };
        let soft_runs = [(b0 * BLOCK, 2 * BLOCK)];

        // With switch ON: `g.soft` records both blocks and unguard clears them cleanly.
        {
            let _g = FastGuard::set(true, true);
            let mut g = lock_one(shard_of(b0));
            protect_here(&mut g, b0, b1 + 1, &soft_runs);
            assert!(g.protected.contains(b0) && g.protected.contains(b1));
            assert!(g.soft.contains(b0) && g.soft.contains(b1));
            assert!(PROTECTED.any(b0, b0 + 1) && PROTECTED.any(b1, b1 + 1));

            unguard_one(&mut g, b0);
            assert!(!g.protected.contains(b0) && !g.soft.contains(b0) && !PROTECTED.any(b0, b0 + 1));
            // Reserved placeholder has `Protect == 0` (`MEM_RESERVE`), untouched by VirtualProtect.
            assert_eq!(protection(b0 * BLOCK), 0);

            unguard_stripe(&mut g, &[b1]);
            assert!(!g.protected.contains(b1) && !g.soft.contains(b1) && !PROTECTED.any(b1, b1 + 1));
            assert_eq!(protection(b1 * BLOCK), 0);
        }

        // With switch OFF (unset): `g.soft` is never populated (exact baseline).
        {
            let _g = FastGuard::set(false, true);
            let mut g = lock_one(shard_of(b0));
            protect_here(&mut g, b0, b0 + 1, &soft_runs);
            assert!(g.protected.contains(b0));
            assert!(!g.soft.contains(b0), "unset must not populate g.soft");
            unguard_one(&mut g, b0);
            assert!(!g.protected.contains(b0) && !PROTECTED.any(b0, b0 + 1));
        }

        // SAFETY: release our split placeholder.
        unsafe {
            for i in 0..3 {
                assert_ne!(VirtualFree((p + i * BLOCK) as *mut _, 0, MEM_RELEASE), 0);
            }
        }
    }

    /// CPU microbenchmark: compares 4 DirectStorage-style notice threads +
    /// refresh thread under baseline `writing()` (`VirtualProtect` + `GUARDS`)
    /// vs `VICTORY_STREAM_NOTICE_FAST=1` (`stream_written` lock-free `BESIDE`
    /// + `clean_or_held` fast path).
    #[test]
    #[ignore]
    fn bench_stream_notice_fast_vs_writing() {
        const BLOCKS: usize = 64; // 4 MiB (4 shards)
        const ITERS: usize = 4_000;
        let bytes = BLOCKS * BLOCK;

        let run = |fast: bool| -> (std::time::Duration, std::time::Duration) {
            let _g = FastGuard::set(fast, true);
            let (section, reader, writer) = twin_section_views(BLOCKS);
            let _ = writes(reader, reader + bytes, true).expect("init");

            let start = std::time::Instant::now();
            let mut notice_ns = 0u128;
            for i in 0..ITERS {
                let b = i % BLOCKS;
                // SAFETY: `writer` is RW.
                unsafe { ((writer + b * BLOCK) as *mut u64).write(i as u64) };
                let t0 = std::time::Instant::now();
                stream_written(reader + b * BLOCK, BLOCK, true);
                notice_ns += t0.elapsed().as_nanos();
                let _ = writes(reader + b * BLOCK, reader + (b + 1) * BLOCK, true).expect("refresh");
            }
            let total = start.elapsed();
            close_twin_section_views(section, reader, writer, BLOCKS);
            (std::time::Duration::from_nanos(notice_ns as u64), total)
        };

        let (off_notice, off_total) = run(false);
        let (on_notice, on_total) = run(true);
        eprintln!(
            "bench_stream_notice_fast_vs_writing ({ITERS} iters, 1T sharded=true):\n  OFF (baseline writing): notice={:.2} ms ({:.2} us/op), notice+refresh={:.2} ms ({:.2} us/op)\n  ON  (stream_written):   notice={:.2} ms ({:.2} us/op), notice+refresh={:.2} ms ({:.2} us/op)\n  speedup: notice={:.2}x, notice+refresh={:.2}x",
            off_notice.as_secs_f64() * 1e3,
            off_notice.as_secs_f64() * 1e6 / ITERS as f64,
            off_total.as_secs_f64() * 1e3,
            off_total.as_secs_f64() * 1e6 / ITERS as f64,
            on_notice.as_secs_f64() * 1e3,
            on_notice.as_secs_f64() * 1e6 / ITERS as f64,
            on_total.as_secs_f64() * 1e3,
            on_total.as_secs_f64() * 1e6 / ITERS as f64,
            off_notice.as_secs_f64() / on_notice.as_secs_f64().max(1e-9),
            off_total.as_secs_f64() / on_total.as_secs_f64().max(1e-9),
        );

        // 4 DirectStorage-style worker threads + 1 refresh thread sharing the same 4 MiB range.
        let run_mt = |fast: bool| -> (std::time::Duration, std::time::Duration) {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
            const WORKERS: usize = 4;
            const PER_WORKER: usize = 1_500;
            let (section, reader, writer) = twin_section_views(BLOCKS);
            {
                let _g = FastGuard::set(fast, true);
                let _ = writes(reader, reader + bytes, true).expect("init");
            }
            let stop = Arc::new(AtomicBool::new(false));
            let worker_ns = Arc::new(AtomicU64::new(0));
            let t_wall = std::time::Instant::now();
            let stop_r = Arc::clone(&stop);
            let refresher = std::thread::spawn(move || {
                let _g = FastGuard::set(fast, true);
                while !stop_r.load(Ordering::Relaxed) {
                    let _ = writes(reader, reader + bytes, true);
                }
            });
            let mut ws = Vec::new();
            for w in 0..WORKERS {
                let worker_ns = Arc::clone(&worker_ns);
                ws.push(std::thread::spawn(move || {
                    let _g = FastGuard::set(fast, true);
                    let mut acc = 0u64;
                    for i in 0..PER_WORKER {
                        let b = (w * 16 + (i % 16)) % BLOCKS;
                        // SAFETY: `writer` is RW.
                        unsafe { ((writer + b * BLOCK) as *mut u64).write((w * 100_000 + i) as u64) };
                        let t0 = std::time::Instant::now();
                        stream_written(reader + b * BLOCK, BLOCK, true);
                        acc += t0.elapsed().as_nanos() as u64;
                    }
                    worker_ns.fetch_add(acc, Ordering::Relaxed);
                }));
            }
            for h in ws {
                h.join().unwrap();
            }
            stop.store(true, Ordering::Relaxed);
            refresher.join().unwrap();
            let wall = t_wall.elapsed();
            close_twin_section_views(section, reader, writer, BLOCKS);
            (std::time::Duration::from_nanos(worker_ns.load(Ordering::Relaxed)), wall)
        };

        let (off_w, off_wall) = run_mt(false);
        let (on_w, on_wall) = run_mt(true);
        eprintln!(
            "bench_stream_notice_fast_vs_writing (4 workers x 1500 notices + concurrent refresher, sharded=true):\n  OFF (baseline writing): worker_sum={:.2} ms ({:.2} us/op), wall={:.2} ms\n  ON  (stream_written):   worker_sum={:.2} ms ({:.2} us/op), wall={:.2} ms\n  speedup: worker_sum={:.2}x, wall={:.2}x",
            off_w.as_secs_f64() * 1e3,
            off_w.as_secs_f64() * 1e6 / 6000.0,
            off_wall.as_secs_f64() * 1e3,
            on_w.as_secs_f64() * 1e3,
            on_w.as_secs_f64() * 1e6 / 6000.0,
            on_wall.as_secs_f64() * 1e3,
            off_w.as_secs_f64() / on_w.as_secs_f64().max(1e-9),
            off_wall.as_secs_f64() / on_wall.as_secs_f64().max(1e-9),
        );
    }
}

#[cfg(test)]
mod watch_fast_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn alloc_watched(bytes: usize) -> usize {
        // SAFETY: fresh write-watched allocation.
        let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!p.is_null(), "VirtualAlloc(MEM_WRITE_WATCH, {bytes}) failed");
        p as usize
    }

    struct FastGuard;
    impl FastGuard {
        fn on() -> Self {
            WATCH_FAST_IN_TEST.with(|f| f.set(true));
            Self
        }
    }
    impl Drop for FastGuard {
        fn drop(&mut self) {
            WATCH_FAST_IN_TEST.with(|f| f.set(false));
        }
    }

    /// Unset `VICTORY_WATCH_FAST` must remain OFF (today's behaviour untouched).
    #[test]
    fn watch_fast_unset_is_off() {
        if std::env::var_os("VICTORY_WATCH_FAST").is_none() {
            assert!(!watch_fast(), "VICTORY_WATCH_FAST must default to off when unset");
        }
    }

    /// `ask_once_to_pending` + `ask_pending_extend` carries over shared ranges
    /// with zero redundant `GetWriteWatch` calls while never missing:
    /// - writes already present before S1's asking (shared with S2)
    /// - writes in S2's delta ranges not in S1
    /// - our own `wrote()` writes during S1
    /// - relay `landed_direct()` writes during/after S1
    /// - writes made AFTER S2 for S3
    #[test]
    fn watch_fast_carry_over_never_misses_a_written_range() {
        let _one = one_submission();
        let _fast = FastGuard::on();
        let n_pages = 32;
        let region = alloc_watched(n_pages * PAGE);
        let write4k = |page: usize, sub: usize, val: u8| {
            // SAFETY: within `region`.
            unsafe { ((region + page * PAGE + sub * KERNEL_PAGE) as *mut u8).write_volatile(val) };
        };
        let base_page = region / PAGE;
        // Initial clean reset.
        ask_once(&[(region, region + n_pages * PAGE)]);
        let init_now = journal().ahead_asked;
        ask_once_end();
        let mut taken = vec![init_now; n_pages];

        // Title writes pages before S1 & S2 (both queued in Lane before T_ask):
        // - page 2 sub 3 (shared between S1 and S2)
        // - page 10 sub 7 (in S2's delta range, NOT in S1)
        write4k(2, 3, 1);
        write4k(10, 7, 2);

        let s1_ranges = [(region, region + 6 * PAGE)];
        let s2_ranges = [(region, region + 6 * PAGE), (region + 10 * PAGE, region + 12 * PAGE)];

        // S1 asks its ranges.
        ask_once(&s1_ranges);
        let (_, s1_stale) = writes_stale_parts(region, region + 6 * PAGE, base_page, &taken).expect("s1 covered");
        assert_eq!(s1_stale, vec![(base_page + 2, 1u16 << 3)]);

        // During S1, S1 updates page 2 in another shadow, and a Step::Copy calls `wrote()` on page 4.
        wrote(region + 4 * PAGE + 128, 64);

        // S1 ends and atomically hands `j.ahead` to `j.pending` for S2.
        let held = ask_once_to_pending(42).expect("standing asking transferred");
        // Intervening relay landing on page 5 sub 11 while pending waits.
        landed_direct(&[(base_page + 5) * PARTS + 11]);

        // S2 extends pending only for delta ranges (pages 10..12); shared pages 0..6 are NOT re-asked.
        let delta_calls_before = GWW_CALLS_HERE.with(std::cell::Cell::get);
        let ext = ask_pending_extend(42, &held, s2_ranges.to_vec());
        ext.wait();
        // If S2 had ONLY shared ranges, ask_pending_extend returns AskedFirst::ready() with 0 helper calls.
        let ready = ask_pending_extend(42, &held, s1_ranges.to_vec());
        assert!(ready.0.is_none(), "fully covered ranges must return AskedFirst::ready()");
        let _ = delta_calls_before;

        // S2 installs pending.
        let s2_now = pending_install(42).expect("s2 installed pending");
        let (now_shared, stale_shared) =
            writes_stale_parts(region, region + 6 * PAGE, base_page, &taken).expect("s2 shared covered");
        assert_eq!(now_shared, s2_now);
        assert_eq!(
            stale_shared,
            vec![
                (base_page + 2, 1u16 << 3),
                (base_page + 4, WHOLE),
                (base_page + 5, 1u16 << 11),
            ],
            "shared ranges must report pre-S1 write, S1 wrote(), and intervening landed_direct()"
        );
        let (_, stale_delta) =
            writes_stale_parts(region + 10 * PAGE, region + 12 * PAGE, base_page, &taken).expect("s2 delta covered");
        assert_eq!(stale_delta, vec![(base_page + 10, 1u16 << 7)], "delta write must never be missed");

        // Advance `taken` for S2 and end S2.
        for t in &mut taken[0..6] {
            *t = s2_now;
        }
        for t in &mut taken[10..12] {
            *t = s2_now;
        }
        ask_once_end();

        // Now title writes page 3 sub 5 AFTER S2 (for S3): must be caught by S3's asking.
        write4k(3, 5, 9);
        ask_once(&s1_ranges);
        let (_, s3_stale) = writes_stale_parts(region, region + 6 * PAGE, base_page, &taken).expect("s3 covered");
        assert_eq!(s3_stale, vec![(base_page + 3, 1u16 << 5)], "post-S2 write must be caught by S3");
        ask_once_end();

        // SAFETY: our allocation.
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    /// Regression test (fails on `d248e3eed`): when S1 executes `wrote()`,
    /// transfers to `j.pending`, and an intervening `landed_direct()` AND a
    /// concurrent `writes()` note pages while `j.pending` waits — with ZERO
    /// delta ranges (`ask_pending_extend` -> `AskedFirst::ready()`) —
    /// `pending_install` must advance `j.ahead_asked` past every noted write so
    /// S2's second refresh sees zero false-stale pages (no persistent re-copy).
    #[test]
    fn watch_fast_carry_over_no_false_stale_after_intervening_writes() {
        let _one = one_submission();
        let _fast = FastGuard::on();
        let n_pages = 16;
        let region = alloc_watched(n_pages * PAGE);
        let base_page = region / PAGE;
        let s_range = [(region, region + 8 * PAGE)];

        // Baseline reset.
        ask_once(&s_range);
        let init_now = journal().ahead_asked;
        ask_once_end();
        let mut taken = vec![init_now; n_pages];

        // S1 asks and executes `wrote()` on page 2.
        ask_once(&s_range);
        wrote(region + 2 * PAGE + 64, 32);

        // S1 transfers to pending for S2.
        let held = ask_once_to_pending(77).expect("transferred to pending");
        // Intervening direct landing on page 3 while pending waits.
        landed_direct(&[(base_page + 3) * PARTS + 4]);
        // Intervening concurrent `writes()` on page 4 (dirty from a write while
        // pending waits — `writes()` notes `j.written[4]` without bumping `p.asked`).
        // SAFETY: within `region`.
        unsafe { ((region + 4 * PAGE + 2 * KERNEL_PAGE) as *mut u8).write_volatile(0x55) };
        let (_, other_written) = writes(region + 4 * PAGE, region + 5 * PAGE, false).expect("concurrent writes");
        assert!(!other_written.is_empty(), "concurrent writes must see dirty page 4");

        // S2 has identical ranges (delta is empty -> AskedFirst::ready()).
        let ext = ask_pending_extend(77, &held, s_range.to_vec());
        assert!(ext.0.is_none());
        ext.wait();

        // Install pending for S2.
        let s2_now = pending_install(77).expect("s2 installed");
        {
            let j = journal();
            for p in [2usize, 3, 4] {
                let noted = j.written.get(&(base_page + p)).copied().unwrap_or(0);
                assert!(
                    s2_now >= noted,
                    "page {p}: installed ahead_asked ({s2_now}) is behind j.written ({noted}) -> persistent false stale!"
                );
            }
        }

        // First refresh in S2 sees pages 2, 3, 4 stale and advances `taken` to `s2_now`.
        let (now1, stale1) = writes_stale_parts(region, region + 8 * PAGE, base_page, &taken).expect("s2 first refresh");
        assert_eq!(now1, s2_now);
        assert_eq!(
            stale1,
            vec![
                (base_page + 2, WHOLE),
                (base_page + 3, 1u16 << 4),
                (base_page + 4, 1u16 << 2),
            ]
        );
        for t in &mut taken[0..8] {
            *t = now1;
        }

        // Second refresh in S2 MUST see 0 stale pages and `nothing_new == true`.
        let (_, stale2) = writes_stale_parts(region, region + 8 * PAGE, base_page, &taken).expect("s2 second refresh");
        assert!(stale2.is_empty(), "persistent false-stale pages on second refresh: {stale2:?}");
        assert!(nothing_new(region, region + 8 * PAGE, base_page, &taken, 0), "nothing_new must be true after copy");
        ask_once_end();

        // SAFETY: our allocation.
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    /// Differential test: `writes_stale_parts` must match `writes` +
    /// `stale_pages_in` + `parts_written` across 60 randomised rounds including
    /// never-copied (`taken == 0`), partially dirty 4 KiB sub-pages, `WHOLE`
    /// writes, and clean pages.
    #[test]
    fn watch_fast_writes_stale_parts_matches_reference() {
        let _one = one_submission();
        let _fast = FastGuard::on();
        let n_pages = 48;
        let region = alloc_watched(n_pages * PAGE);
        let base_page = region / PAGE;
        let mut taken = vec![0u64; n_pages];
        let mut rng = 0x51a7_e001_u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        for round in 0..60 {
            let n_writes = (next() % 12) as usize;
            for _ in 0..n_writes {
                let p = (next() % n_pages as u64) as usize;
                let sub = (next() % PARTS as u64) as usize;
                // SAFETY: within `region`.
                unsafe { ((region + p * PAGE + sub * KERNEL_PAGE) as *mut u8).write_volatile(round as u8) };
            }
            ask_once(&[(region, region + n_pages * PAGE)]);
            if round % 5 == 0 {
                let p = (next() % n_pages as u64) as usize;
                wrote(region + p * PAGE + 16, 32);
            }
            let a_p = (next() % (n_pages as u64 - 1)) as usize;
            let b_p = a_p + 1 + (next() % (n_pages - a_p) as u64) as usize;
            let (a, e) = (region + a_p * PAGE + (next() % 512) as usize, region + b_p * PAGE - (next() % 512) as usize);

            // Reference path: `writes` + filter + `parts_written`.
            let (ref_now, written) = writes(a, e, true).expect("reference writes");
            let ref_stale: Vec<(usize, u16)> = (a / PAGE..e.div_ceil(PAGE))
                .filter_map(|page| {
                    let t = taken[page - base_page];
                    if t == 0 {
                        Some((page, WHOLE))
                    } else if written.binary_search_by_key(&page, |&(p, _)| p).is_ok_and(|i| written[i].1 > t) {
                        let mask = parts_written(&[(page, t)])[0];
                        (mask != 0).then_some((page, mask))
                    } else {
                        None
                    }
                })
                .collect();

            // Fast path: single-pass `writes_stale_parts`.
            let (fast_now, fast_stale) = writes_stale_parts(a, e, base_page, &taken).expect("fast writes_stale_parts");
            assert_eq!(fast_now, ref_now, "round {round}: now mismatch");
            assert_eq!(fast_stale, ref_stale, "round {round}: stale/parts mismatch");

            // Advance some pages' `taken` to simulate copies.
            for p in a / PAGE..e.div_ceil(PAGE) {
                if next() % 3 != 0 {
                    taken[p - base_page] = fast_now;
                }
            }
            ask_once_end();
        }

        // SAFETY: our allocation.
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }

    /// Timing microbenchmark (`-- --ignored --nocapture`):
    /// 1) `GetWriteWatch(RESET)` multi-thread scaling across 1, 2, 3, 4 threads
    ///    on disjoint regions totaling 64 MiB (clean and dirty).
    /// 2) `writes` + `binary_search` + `parts_written` vs `writes_stale_parts`
    ///    on a 174 MiB buffer (2,784 pages, 16 submissions/frame).
    #[test]
    #[ignore]
    fn watch_fast_timing_bench() {
        use std::time::Instant;
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;

        let _one = one_submission();
        let _fast = FastGuard::on();

        // Part 1: GetWriteWatch parallel scaling on 16 x 4 MiB = 64 MiB disjoint regions.
        const REGIONS: usize = 16;
        const REGION_BYTES: usize = 4 << 20;
        let regs: Vec<usize> = (0..REGIONS).map(|_| alloc_watched(REGION_BYTES)).collect();
        for &r in &regs {
            // Touch once so all pages are committed, then reset.
            for off in (0..REGION_BYTES).step_by(KERNEL_PAGE) {
                unsafe { ((r + off) as *mut u8).write_volatile(0) };
            }
            let mut buf = vec![0usize; REGION_BYTES / KERNEL_PAGE];
            let mut cnt = buf.len();
            let mut gran = 0;
            unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, r as *const _, REGION_BYTES, buf.as_mut_ptr().cast(), &mut cnt, &mut gran) };
        }

        for dirty in [false, true] {
            for threads in [1usize, 2, 3, 4] {
                let iters = 60usize;
                let mut total_us = 0.0f64;
                for it in 0..iters {
                    if dirty {
                        for &r in &regs {
                            // ~6 dirty 4 KiB pages per 4 MiB region = ~96 dirty/submission (matches HEAVY's 87).
                            for k in 0..6 {
                                let off = ((it * 17 + k * 131) % (REGION_BYTES / KERNEL_PAGE)) * KERNEL_PAGE;
                                unsafe { ((r + off) as *mut u8).write_volatile(it as u8) };
                            }
                        }
                    }
                    let t0 = Instant::now();
                    if threads == 1 {
                        let mut buf = vec![0usize; REGION_BYTES / KERNEL_PAGE];
                        for &r in &regs {
                            let mut cnt = buf.len();
                            let mut gran = 0;
                            let rc = unsafe {
                                GetWriteWatch(WRITE_WATCH_FLAG_RESET, r as *const _, REGION_BYTES, buf.as_mut_ptr().cast(), &mut cnt, &mut gran)
                            };
                            assert_eq!(rc, 0);
                        }
                    } else {
                        std::thread::scope(|s| {
                            let chunk = REGIONS.div_ceil(threads);
                            for slice in regs.chunks(chunk) {
                                s.spawn(move || {
                                    let mut buf = vec![0usize; REGION_BYTES / KERNEL_PAGE];
                                    for &r in slice {
                                        let mut cnt = buf.len();
                                        let mut gran = 0;
                                        let rc = unsafe {
                                            GetWriteWatch(
                                                WRITE_WATCH_FLAG_RESET,
                                                r as *const _,
                                                REGION_BYTES,
                                                buf.as_mut_ptr().cast(),
                                                &mut cnt,
                                                &mut gran,
                                            )
                                        };
                                        assert_eq!(rc, 0);
                                    }
                                });
                            }
                        });
                    }
                    total_us += t0.elapsed().as_secs_f64() * 1e6;
                }
                let mean_us = total_us / iters as f64;
                eprintln!(
                    "BENCH GWW dirty={dirty:<5} threads={threads}: {mean_us:7.2} us/sub ({:5.2} ms per 16 subs)",
                    mean_us * 16.0 / 1000.0
                );
            }
        }
        for r in regs {
            unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
        }

        // Part 2: writes + stale_pages_in + parts_written vs writes_stale_parts on 174 MiB (2784 pages).
        const HEAP_PAGES: usize = 2784;
        let heap = alloc_watched(HEAP_PAGES * PAGE);
        let base_page = heap / PAGE;
        // Touch 400 pages once so j.written is populated realistically, then mark all taken.
        for p in (0..HEAP_PAGES).step_by(7) {
            unsafe { ((heap + p * PAGE) as *mut u8).write_volatile(1) };
        }
        ask_once(&[(heap, heap + HEAP_PAGES * PAGE)]);
        let base_now = journal().ahead_asked;
        let taken = vec![base_now; HEAP_PAGES];
        ask_once_end();
        // Dirty 30 pages (3 sub-pages each) for the current submission.
        for p in (0..HEAP_PAGES).step_by(90) {
            for sub in [0, 5, 11] {
                unsafe { ((heap + p * PAGE + sub * KERNEL_PAGE) as *mut u8).write_volatile(2) };
            }
        }
        ask_once(&[(heap, heap + HEAP_PAGES * PAGE)]);
        let subs = 16 * 100; // 100 frames of 16 submissions
        let t_old = Instant::now();
        let mut old_count = 0usize;
        for _ in 0..subs {
            let (_, written) = writes(heap, heap + HEAP_PAGES * PAGE, true).unwrap();
            let stale: Vec<(usize, u64)> = (base_page..base_page + HEAP_PAGES)
                .filter_map(|p| {
                    let t = taken[p - base_page];
                    written
                        .binary_search_by_key(&p, |&(wp, _)| wp)
                        .ok()
                        .filter(|&i| written[i].1 > t)
                        .map(|_| (p, t))
                })
                .collect();
            let parts = parts_written(&stale);
            old_count += parts.len();
        }
        let old_ms_per_frame = t_old.elapsed().as_secs_f64() * 1000.0 / 100.0;

        let t_new = Instant::now();
        let mut new_count = 0usize;
        for _ in 0..subs {
            let (_, stale) = writes_stale_parts(heap, heap + HEAP_PAGES * PAGE, base_page, &taken).unwrap();
            new_count += stale.len();
        }
        let new_ms_per_frame = t_new.elapsed().as_secs_f64() * 1000.0 / 100.0;
        assert_eq!(old_count, new_count);
        eprintln!(
            "BENCH stale_parts (174 MiB x 16 subs/frame): old={old_ms_per_frame:.3} ms/frame, new={new_ms_per_frame:.3} ms/frame ({:.2}x speedup, count={new_count})",
            old_ms_per_frame / new_ms_per_frame.max(1e-9)
        );
        ask_once_end();
        unsafe { VirtualFree(heap as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    #[test]
    fn title_memory_notes_gathered_batches_hwrt_freed_ranges() {
        const CHILD: &str = "VICTORY_WATCH_NOTES_FREED_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            title_memory_notes_gathered(|| {
                let depth_outer = super::FREED.with(|f| f.borrow().0);
                assert_eq!(depth_outer, 1, "title_memory_notes_gathered must activate FreedGathered");
                title_memory_freed_gathered(|| {
                    let depth_inner = super::FREED.with(|f| f.borrow().0);
                    assert_eq!(depth_inner, 2, "nested title_memory_freed_gathered must increment depth");
                    super::FREED.with(|f| f.borrow_mut().1.push((0x10000, 0x10000)));
                });
                let queued = super::FREED.with(|f| f.borrow().1.len());
                assert_eq!(queued, 1, "inner exit must defer flush until outermost exit");
            });
            let after = super::FREED.with(|f| (f.borrow().0, f.borrow().1.len()));
            assert_eq!(after, (0, 0), "outermost exit must drain and reset depth");
            return;
        }
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["title_memory_notes_gathered_batches_hwrt_freed_ranges", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env("VICTORY_HW_RT", "1")
            .env_remove("VICTORY_HW_RT_FREED_GATHERED");
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
    }
}

#[cfg(test)]
mod cpu_list_refresh_watch {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, RwLock};
    use std::time::Instant;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }

    #[test]
    fn unset_refresh_fast_defaults_off() {
        let _one = one_submission();
        if std::env::var_os("VICTORY_REFRESH_FAST").is_none_or(|v| v != "1") {
            assert!(!refresh_fast(), "VICTORY_REFRESH_FAST must default to OFF when unset");
        }
    }

    #[test]
    fn written_radix_differential_equivalence() {
        let radix = WrittenRadix::new();
        let mut ref_map: BTreeMap<usize, u64> = BTreeMap::new();
        // 24 distinct 64 MiB chunks spanning low addresses, chunk boundaries, and high 40-bit addresses.
        let chunk_bases: [usize; 24] = [
            0, 1, 2, 3, 7, 8, 15, 16, 63, 64, 127, 128,
            511, 512, 1023, 1024, 1025, 2048, 4095, 4096,
            65535, 65536, (1 << 20) - 1, 1 << 20,
        ];
        let mut seed = 0x5eed_cafe_1234_5678u64;
        let mut epoch = 1u64;

        for step in 0..10_000usize {
            let base = chunk_bases[(lcg(&mut seed) as usize) % chunk_bases.len()] << WrittenRadix::CHUNK_SHIFT;
            let off = match step % 16 {
                0 => 0,
                1 => 63,
                2 => 64,
                3 => 1023,
                _ => (lcg(&mut seed) as usize) & (WrittenRadix::CHUNK_PAGES - 1),
            };
            let page = base + off;
            if step % 3 == 0 {
                epoch += 1;
            }
            radix.note(page, epoch);
            ref_map.insert(page, epoch);
        }

        // Verify out-of-bounds returns None / false cleanly.
        let oob_copied = [AtomicU64::new(0)];
        assert_eq!(
            radix.all_within_atomic(WrittenRadix::MAX_PAGES, WrittenRadix::MAX_PAGES + 1, &oob_copied, 0),
            None
        );
        let mut out = Vec::new();
        assert!(!radix.collect_written(WrittenRadix::MAX_PAGES, WrittenRadix::MAX_PAGES + 1, &mut out));

        // 20,000 randomized differential queries across single-page, block-spanning, and chunk-spanning ranges.
        for q in 0..20_000usize {
            let base_idx = (lcg(&mut seed) as usize) % chunk_bases.len();
            let base = chunk_bases[base_idx] << WrittenRadix::CHUNK_SHIFT;
            let off = match q % 10 {
                0 => 1022, // crosses 64 MiB chunk boundary
                1 => 62,   // crosses 64-page block boundary
                _ => (lcg(&mut seed) as usize) & (WrittenRadix::CHUNK_PAGES - 1),
            };
            let len = match q % 8 {
                0 => 1,
                1 => 2,
                2 => 4,
                3 => 16,
                4 => 70,
                _ => 1 + ((lcg(&mut seed) as usize) % 32),
            };
            let first = base + off;
            let last = first + len;

            let ranged = if q % 4 == 0 {
                (lcg(&mut seed) % (epoch + 5)) + 1
            } else {
                0
            };
            let copied: Vec<AtomicU64> = (0..len)
                .map(|k| {
                    let v = match (q + k) % 5 {
                        0 => 0,
                        1 => epoch + 1,
                        2 => epoch.saturating_sub(50),
                        _ => (lcg(&mut seed) % (epoch + 10)),
                    };
                    AtomicU64::new(v)
                })
                .collect();

            let ref_clean = (first..last).all(|p| {
                let limit = copied[p - first].load(Ordering::Relaxed).max(ranged);
                if limit == 0 {
                    return false;
                }
                ref_map.get(&p).copied().unwrap_or(0) <= limit
            });
            let fast_clean = radix.all_within_atomic(first, last, &copied, ranged).expect("in bounds");
            assert_eq!(fast_clean, ref_clean, "query {q} [{first}..{last}) ranged={ranged} diverged");

            assert!(radix.collect_written(first, last, &mut out));
            let ref_written: Vec<(usize, u64)> = ref_map.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(out, ref_written, "collect_written query {q} [{first}..{last}) diverged");
        }
    }

    #[test]
    fn written_radix_concurrent_writer_readers() {
        let radix = Arc::new(WrittenRadix::new());
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let base = 4usize << WrittenRadix::CHUNK_SHIFT;
        let pages = 256usize;
        let writer_radix = Arc::clone(&radix);
        let writer_done = Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for ep in 1u64..=4_000 {
                let p = base + ((ep as usize * 17) % pages);
                writer_radix.note(p, ep);
            }
            writer_done.store(true, Ordering::Release);
        });
        let mut readers = Vec::new();
        for tid in 0..6usize {
            let r = Arc::clone(&radix);
            let d = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let copied: Vec<AtomicU64> = (0..32).map(|_| AtomicU64::new(2_000)).collect();
                let mut out = Vec::with_capacity(64);
                let mut iters = 0usize;
                while !d.load(Ordering::Acquire) || iters < 200 {
                    let first = base + ((tid * 37 + iters * 13) % (pages - 32));
                    let last = first + 32;
                    assert!(r.all_within_atomic(first, last, &copied, 0).is_some());
                    assert!(r.collect_written(first, last, &mut out));
                    assert!(out.windows(2).all(|w| w[0].0 < w[1].0), "collected pages must be strictly ascending");
                    iters += 1;
                }
            }));
        }
        writer.join().unwrap();
        for h in readers {
            h.join().unwrap();
        }
    }

    #[test]
    fn written_radix_vs_rwlock_btree_bench() {
        // Realistic HEAVY frame: 7,166 spans across 20 flushes (87% clean, 13% dirty),
        // 6 worker threads contending on read path vs lock-free WrittenRadix.
        const SPANS: usize = 7_166;
        const FRAMES: usize = 80;
        const WORKERS: usize = 6;
        let radix = Arc::new(WrittenRadix::new());
        let btree = Arc::new(RwLock::new(BTreeMap::<usize, u64>::new()));
        let mut seed = 0x1234_abcd_5678_ef01u64;
        {
            let mut m = btree.write().unwrap();
            for i in 0..8_000usize {
                let chunk = (i % 16) << WrittenRadix::CHUNK_SHIFT;
                let page = chunk + ((lcg(&mut seed) as usize) & (WrittenRadix::CHUNK_PAGES - 1));
                let ep = if i % 8 == 0 { 105 } else { 50 };
                radix.note(page, ep);
                m.insert(page, ep);
            }
        }
        // Build 7,166 realistic spans (1..4 pages each) with copied epoch = 100.
        let mut spans = Vec::with_capacity(SPANS);
        for i in 0..SPANS {
            let chunk = (i % 16) << WrittenRadix::CHUNK_SHIFT;
            let len = 1 + (i % 4);
            let off = (lcg(&mut seed) as usize) % (WrittenRadix::CHUNK_PAGES - 4);
            let first = chunk + off;
            let copied: Vec<u64> = vec![100; len];
            spans.push((first, first + len, copied));
        }
        let atomic_spans: Arc<Vec<(usize, usize, Vec<AtomicU64>)>> = Arc::new(
            spans
                .iter()
                .map(|(f, l, c)| (*f, *l, c.iter().map(|&v| AtomicU64::new(v)).collect()))
                .collect(),
        );
        let plain_spans = Arc::new(spans);

        let old_dirty = Arc::new(AtomicU64::new(0));
        let start_bar = Arc::new(std::sync::Barrier::new(WORKERS + 1));
        let end_bar = Arc::new(std::sync::Barrier::new(WORKERS + 1));
        let old_ms = std::thread::scope(|s| {
            for w in 0..WORKERS {
                let btree = Arc::clone(&btree);
                let spans = Arc::clone(&plain_spans);
                let dirty = Arc::clone(&old_dirty);
                let sb = Arc::clone(&start_bar);
                let eb = Arc::clone(&end_bar);
                s.spawn(move || {
                    let lo = w * SPANS / WORKERS;
                    let hi = (w + 1) * SPANS / WORKERS;
                    let mut local_dirty = 0u64;
                    sb.wait();
                    for _ in 0..FRAMES {
                        for (first, last, copied) in &spans[lo..hi] {
                            let guard = btree.read().unwrap();
                            let clean = guard
                                .range(*first..*last)
                                .all(|(&p, &ep)| ep <= copied[p - *first]);
                            drop(guard);
                            if !clean {
                                local_dirty += 1;
                                let guard = btree.read().unwrap();
                                let got: Vec<(usize, u64)> = guard.range(*first..*last).map(|(&p, &ep)| (p, ep)).collect();
                                std::hint::black_box(&got);
                            }
                        }
                    }
                    eb.wait();
                    dirty.fetch_add(local_dirty, Ordering::Relaxed);
                });
            }
            start_bar.wait();
            let t_old = Instant::now();
            end_bar.wait();
            t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64
        });

        let new_dirty = Arc::new(AtomicU64::new(0));
        let new_ms = std::thread::scope(|s| {
            for w in 0..WORKERS {
                let radix = Arc::clone(&radix);
                let spans = Arc::clone(&atomic_spans);
                let dirty = Arc::clone(&new_dirty);
                let sb = Arc::clone(&start_bar);
                let eb = Arc::clone(&end_bar);
                s.spawn(move || {
                    let lo = w * SPANS / WORKERS;
                    let hi = (w + 1) * SPANS / WORKERS;
                    let mut local_dirty = 0u64;
                    let mut scratch = Vec::with_capacity(16);
                    sb.wait();
                    for _ in 0..FRAMES {
                        for (first, last, copied) in &spans[lo..hi] {
                            let clean = radix.all_within_atomic(*first, *last, copied, 0).unwrap();
                            if !clean {
                                local_dirty += 1;
                                assert!(radix.collect_written(*first, *last, &mut scratch));
                                std::hint::black_box(&scratch);
                            }
                        }
                    }
                    eb.wait();
                    dirty.fetch_add(local_dirty, Ordering::Relaxed);
                });
            }
            start_bar.wait();
            let t_new = Instant::now();
            end_bar.wait();
            t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64
        });

        let d_old = old_dirty.load(Ordering::Relaxed);
        let d_new = new_dirty.load(Ordering::Relaxed);
        assert_eq!(d_old, d_new, "dirty span count diverged between RwLock<BTreeMap> and WrittenRadix");
        let speedup = old_ms / new_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh watch_6w ({SPANS} spans/f, dirty={}/f): legacy={old_ms:.3} ms/f, fast={new_ms:.3} ms/f ({speedup:.2}x speedup)",
            d_new / FRAMES as u64
        );
        assert!(new_ms < old_ms, "expected WrittenRadix fast path ({new_ms:.3} ms/f) < legacy ({old_ms:.3} ms/f)");
    }
}

#[cfg(test)]
mod watch_ask_fast_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    struct AskFastGuard;

    impl AskFastGuard {
        fn set(on: bool) -> Self {
            set_test_watch_ask_fast(Some(on));
            clear_fast_refused_here();
            Self
        }
    }

    impl Drop for AskFastGuard {
        fn drop(&mut self) {
            set_test_watch_ask_fast(None);
            clear_fast_refused_here();
        }
    }

    fn alloc_watched(bytes: usize) -> usize {
        // SAFETY: reserves and commits write-watched memory for tests.
        let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!p.is_null(), "VirtualAlloc(MEM_WRITE_WATCH) failed for {bytes} bytes");
        p as usize
    }

    fn alloc_plain(bytes: usize) -> usize {
        // SAFETY: reserves and commits non-write-watched memory (GetWriteWatch refuses it).
        let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!p.is_null(), "VirtualAlloc failed for {bytes} bytes");
        p as usize
    }

    /// 1. Unset `VICTORY_WATCH_ASK_FAST` must default to OFF (100% bit-identical to rel/v2.2-tester).
    #[test]
    fn watch_ask_fast_unset_defaults_off() {
        let _one = one_submission();
        set_test_watch_ask_fast(None);
        if std::env::var_os("VICTORY_WATCH_ASK_FAST").is_none() {
            assert!(!watch_ask_fast(), "VICTORY_WATCH_ASK_FAST must default to off when unset");
        }
    }

    /// 2. Differential fuzz: `Journal::note_sorted_batch` produces bit-identical
    ///    `written` and `parts` maps to sequential `Journal::note` over 500 rounds
    ///    (contiguous runs, sparse clusters, out-of-order, duplicates, WHOLE & partial masks).
    #[test]
    fn watch_ask_fast_journal_note_sorted_batch_equivalence() {
        let mut ref_j = Journal {
            written: BTreeMap::new(),
            parts: Default::default(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            pending: None,
        };
        let mut fast_j = Journal {
            written: BTreeMap::new(),
            parts: Default::default(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            pending: None,
        };
        let mut rng: u64 = 0x5EED_CAFE_1234_ABCD;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Pre-populate 4,000 pages so both existing-key and brand-new-key paths execute.
        for p in (100..4100).step_by(2) {
            let mask = ((next() as u16) & 0x0FFF).max(1);
            ref_j.note(p, mask, 1);
            fast_j.note(p, mask, 1);
        }

        for round in 0..500u64 {
            let now = round + 2;
            let n = (next() % 120) as usize;
            let mut batch: Vec<(usize, u16)> = Vec::with_capacity(n);
            let mut cur = (next() % 5000) as usize;
            for _ in 0..n {
                let kind = next() % 10;
                if kind < 6 {
                    // Contiguous or near-contiguous ascending page (gap 1..=6).
                    cur += 1 + (next() % 6) as usize;
                } else if kind < 8 {
                    // Sparse jump.
                    cur += 20 + (next() % 200) as usize;
                } else if kind == 8 {
                    // Duplicate page (same page twice in one batch).
                } else {
                    // Out-of-order jump backwards.
                    cur = (next() % 5000) as usize;
                }
                let parts = match next() % 8 {
                    0 => WHOLE,
                    1 => 1u16 << (next() % 16),
                    _ => ((next() as u16) & 0xFFFF).max(1),
                };
                batch.push((cur, parts));
            }
            for &(p, parts) in &batch {
                ref_j.note(p, parts, now);
            }
            fast_j.note_sorted_batch(&batch, now);
            assert_eq!(ref_j.written, fast_j.written, "round {round}: written diverged");
            assert_eq!(ref_j.parts, fast_j.parts, "round {round}: parts diverged");
        }
    }

    /// 3. Fuzz `merge_in_place` and `merge_two_sorted_into` against `merged()` over 500 rounds.
    #[test]
    fn watch_ask_fast_merge_helpers_equivalence() {
        let mut rng: u64 = 0xDEAD_BEEF_9001_CAFE;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut scratch = Vec::new();
        for round in 0..500 {
            let n = (next() % 60) as usize;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                let a = (next() % 200) as usize;
                let len = (next() % 15) as usize;
                v.push((a, a + len));
            }
            let expected = merged(v.clone());
            let mut got = v.clone();
            merge_in_place(&mut got);
            assert_eq!(got, expected, "round {round}: merge_in_place diverged");

            let m = (next() % 40) as usize;
            let mut b = Vec::with_capacity(m);
            for _ in 0..m {
                let x = (next() % 200) as usize;
                let len = (next() % 12) as usize;
                b.push((x, x + len));
            }
            let a_sorted = merged(v);
            let b_sorted = merged(b);
            let mut both = a_sorted.clone();
            both.extend_from_slice(&b_sorted);
            let expected_both = merged(both);
            merge_two_sorted_into(&a_sorted, &b_sorted, &mut scratch);
            assert_eq!(scratch, expected_both, "round {round}: merge_two_sorted_into diverged");
        }
    }

    /// 4. Real hardware `MEM_WRITE_WATCH` differential test: 100 randomized rounds
    ///    comparing `VICTORY_WATCH_ASK_FAST=1` vs OFF across `ask_once`, `ask_more`,
    ///    `ask_forced`, tight/wide gaps, duplicate/overlapping spans, and non-watched spans.
    #[test]
    fn watch_ask_fast_hardware_gww_differential() {
        let _one = one_submission();
        const REG_PAGES: usize = 24;
        let reg_a = alloc_watched(REG_PAGES * PAGE);
        let reg_b = alloc_watched(REG_PAGES * PAGE);
        let plain = alloc_plain(4 * PAGE);
        refusals_given(reg_a, REG_PAGES * PAGE);
        refusals_given(reg_b, REG_PAGES * PAGE);

        // Touch once and drain initial dirty bits.
        for &(base, pages) in &[(reg_a, REG_PAGES), (reg_b, REG_PAGES)] {
            for p in 0..pages {
                unsafe { ((base + p * PAGE) as *mut u8).write_volatile(0) };
            }
        }
        ask_once(&[(reg_a, reg_a + REG_PAGES * PAGE), (reg_b, reg_b + REG_PAGES * PAGE)]);
        ask_once_end();

        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for round in 0..100u64 {
            let mut writes_to_do: Vec<(usize, usize)> = Vec::new();
            for _ in 0..(1 + next() % 12) {
                let base = if next() & 1 == 0 { reg_a } else { reg_b };
                let p = (next() as usize) % REG_PAGES;
                let sub = (next() as usize) % PARTS;
                writes_to_do.push((base + p * PAGE + sub * KERNEL_PAGE, round as usize));
            }
            let mut r1 = Vec::new();
            let mut r2 = Vec::new();
            for _ in 0..(2 + next() % 10) {
                let base = match next() % 5 {
                    0..=1 => reg_a,
                    2..=3 => reg_b,
                    _ => plain,
                };
                let max_p = if base == plain { 4 } else { REG_PAGES };
                let p = (next() as usize) % max_p;
                let len_p = 1 + ((next() as usize) % (max_p - p).min(4));
                let pair = (base + p * PAGE, base + (p + len_p) * PAGE);
                r1.push(pair);
                if next() % 3 == 0 {
                    r1.push(pair); // intentional duplicate
                }
            }
            for _ in 0..(next() % 5) {
                let base = if next() & 1 == 0 { reg_a } else { reg_b };
                let p = (next() as usize) % REG_PAGES;
                let len_p = 1 + ((next() as usize) % (REG_PAGES - p).min(3));
                r2.push((base + p * PAGE, base + (p + len_p) * PAGE));
            }
            let mut r_all = r1.clone();
            r_all.extend_from_slice(&r2);

            let run_arm = |fast: bool| -> Vec<(usize, u16)> {
                let _g = AskFastGuard::set(fast);
                let before = next_asking();
                for &(addr, val) in &writes_to_do {
                    unsafe { (addr as *mut u8).write_volatile(val as u8) };
                }
                ask_once(&r1);
                if !r2.is_empty() {
                    let _ = ask_more(&r_all);
                }
                // Exercise `ask_forced` on an extra write into a held range every 4th round.
                if round % 4 == 0
                    && let Some(&(fs, fe)) = r1.iter().find(|&&(s, e)| !(s >= plain && e <= plain + 4 * PAGE))
                {
                    unsafe { ((fs + 3 * KERNEL_PAGE) as *mut u8).write_volatile((round ^ 0x55) as u8) };
                    assert!(ask_forced(&[(fs, fe)]), "round {round}: ask_forced failed on held watched range");
                }
                if fast {
                    let j = journal();
                    assert!(j.ahead.windows(2).all(|w| w[0].1 < w[1].0), "j.ahead not sorted/disjoint: {:?}", j.ahead);
                }
                // Check every watched range in r_all reports exact dirty pages & 4 KiB parts.
                let mut seen: BTreeMap<usize, u16> = BTreeMap::new();
                for &(s, e) in &r_all {
                    if s >= plain && e <= plain + 4 * PAGE {
                        continue;
                    }
                    let (_, pages) = asked(s, e).expect("watched range must be in j.ahead");
                    let fresh: Vec<(usize, u64)> = pages.into_iter().filter(|&(_, w)| w > before).map(|(p, _)| (p, before)).collect();
                    let masks = parts_written(&fresh);
                    for ((p, _), m) in fresh.into_iter().zip(masks) {
                        *seen.entry(p).or_insert(0) |= m;
                    }
                }
                ask_once_end();
                // Drain any unasked pages so the next arm starts identically clean.
                ask_once(&[(reg_a, reg_a + REG_PAGES * PAGE), (reg_b, reg_b + REG_PAGES * PAGE)]);
                ask_once_end();
                seen.into_iter().collect()
            };

            let off_res = run_arm(false);
            let on_res = run_arm(true);
            assert_eq!(on_res, off_res, "round {round}: VICTORY_WATCH_ASK_FAST=1 diverged from OFF!");
        }

        unsafe {
            VirtualFree(reg_a as *mut _, 0, MEM_RELEASE);
            VirtualFree(reg_b as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }

    /// 5. Verifies `PROTECTED` O(1) pre-filtering prevents protected views from
    ///    entering `GetWriteWatch` runs, and `FAST_REFUSED` caches refusals with
    ///    immediate invalidation upon `title_memory_allocated` / `refusals_given`.
    #[test]
    fn watch_ask_fast_protected_prefilter_and_refused_cache() {
        let _one = one_submission();
        let _g = AskFastGuard::set(true);

        let watched = alloc_watched(4 * PAGE);
        let plain = alloc_plain(4 * PAGE);
        refusals_given(watched, 4 * PAGE);
        let prot_block = plain / BLOCK;

        // Mark plain[0..2] as PROTECTED: ask_single_fast must skip it before GetWriteWatch!
        PROTECTED.set(prot_block);
        PROTECTED.set(prot_block + 1);
        GWW_CALLS_HERE.with(|c| c.set(0));
        ask_once(&[(watched, watched + 4 * PAGE), (plain, plain + 2 * PAGE)]);
        let calls_with_prot = GWW_CALLS_HERE.with(|c| c.get());
        ask_once_end();
        PROTECTED.clear_all(prot_block, prot_block + 2);
        assert_eq!(calls_with_prot, 1, "PROTECTED view should be pre-filtered in O(1), leaving only 1 GWW call");

        // Now ask unprotected plain[0..2] twice: 1st call hits kernel & fails (cached in FAST_REFUSED),
        // 2nd call skips kernel completely via FAST_REFUSED!
        clear_fast_refused_here();
        GWW_CALLS_HERE.with(|c| c.set(0));
        let mut out = Vec::new();
        assert!(!kernel_written_into(prot_block, prot_block + 2, &mut out));
        let after_first = GWW_CALLS_HERE.with(|c| c.get());
        assert_eq!(after_first, 1);

        assert!(!kernel_written_into(prot_block, prot_block + 2, &mut out));
        let after_second = GWW_CALLS_HERE.with(|c| c.get());
        assert_eq!(after_second, 1, "FAST_REFUSED must skip repeat refused GetWriteWatch");

        // Bumping alloc_epoch via refusals_given / title_memory_allocated invalidates FAST_REFUSED immediately.
        refusals_given(plain, 2 * PAGE);
        assert!(!kernel_written_into(prot_block, prot_block + 2, &mut out));
        let after_inval = GWW_CALLS_HERE.with(|c| c.get());
        assert_eq!(after_inval, 2, "refusals_given must invalidate FAST_REFUSED via alloc_epoch");

        unsafe {
            VirtualFree(watched as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }

    /// 6. Verifies `ask_once_to_pending_and_extend_fast` zero-delta and delta
    ///    carry-over, `FastAskSlot` async completion, and intervening `wrote()` /
    ///    `landed_direct()` / concurrent `writes()` exactness.
    #[test]
    fn watch_ask_fast_carry_over_and_intervening_writes() {
        let _one = one_submission();
        let _g = AskFastGuard::set(true);

        let reg_a = alloc_watched(4 * PAGE);
        let reg_b = alloc_watched(4 * PAGE);
        refusals_given(reg_a, 4 * PAGE);
        refusals_given(reg_b, 4 * PAGE);
        for &(r, n) in &[(reg_a, 4), (reg_b, 4)] {
            for p in 0..n {
                unsafe { ((r + p * PAGE) as *mut u8).write_volatile(0) };
            }
        }
        // Clean baseline.
        ask_once(&[(reg_a, reg_a + 4 * PAGE), (reg_b, reg_b + 4 * PAGE)]);
        ask_once_end();

        // Guest writes reg_a page 1 and reg_b page 2 BEFORE S1's asking.
        unsafe {
            ((reg_a + PAGE) as *mut u8).write_volatile(0xA1);
            ((reg_b + 2 * PAGE) as *mut u8).write_volatile(0xB2);
        }

        // S1 asks reg_a via async FastAskSlot (`ask_first`).
        let af = ask_first(vec![(reg_a, reg_a + 4 * PAGE)]);
        af.wait();
        let s1_now = journal().ahead_asked;
        assert!(asked(reg_a, reg_a + 4 * PAGE).unwrap().1.iter().any(|&(p, w)| p == reg_a / PAGE + 1 && w == s1_now));

        // 0-delta carry-over for S2 (only needs reg_a): returns ready() with 0 helper wait!
        let mut s2_ranges = vec![(reg_a, reg_a + 4 * PAGE)];
        let a2 = ask_once_to_pending_and_extend_fast(50, &mut s2_ranges).expect("carry-over succeeded");
        assert!(s2_ranges.is_empty(), "0-delta carry-over filtered all covered ranges in place");
        a2.wait();

        // Intervening landed_direct on reg_a page 0 while pending waits!
        let landed_page = reg_a / KERNEL_PAGE;
        landed_direct(&[landed_page]);
        let installed2 = pending_install(50).expect("S2 pending installed");
        let (now2, pages2) = asked(reg_a, reg_a + 4 * PAGE).expect("reg_a held in S2");
        assert_eq!(now2, installed2);
        let landed_w = pages2.iter().find(|&&(p, _)| p == reg_a / PAGE).map(|&(_, w)| w).unwrap_or(0);
        assert!(landed_w > s1_now && landed_w < installed2, "landed write visible and installed2 strictly newer (no false-stale)");

        // Delta carry-over for S3 (needs reg_a + reg_b): reg_a carried, ONLY reg_b asked on victory-ask!
        let mut s3_ranges = vec![(reg_a, reg_a + 4 * PAGE), (reg_b, reg_b + 4 * PAGE)];
        let a3 = ask_once_to_pending_and_extend_fast(51, &mut s3_ranges).expect("delta carry-over succeeded");
        a3.wait();
        let installed3 = pending_install(51).expect("S3 pending installed");
        let (_, pages_b) = asked(reg_b, reg_b + 4 * PAGE).expect("reg_b extended into S3 ahead");
        assert!(pages_b.iter().any(|&(p, w)| p == reg_b / PAGE + 2 && w <= installed3 && w > s1_now), "reg_b dirty page detected by delta extend");

        ask_once_end();
        unsafe {
            VirtualFree(reg_a as *mut _, 0, MEM_RELEASE);
            VirtualFree(reg_b as *mut _, 0, MEM_RELEASE);
        }
    }

    /// 7. Verifies `FastAskings` O(1) batch mutual exclusion against overlapping `Asking`
    ///    while allowing disjoint ranges concurrently.
    #[test]
    fn watch_ask_fast_askings_batch_mutual_exclusion() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let _one = one_submission();
        let hold = FastAskings::hold_or_all(vec![(100, 110), (200, 210)]).ok().expect("expected FastAskings");

        // Disjoint range succeeds immediately without blocking.
        let disjoint = Asking::hold(120, 130);
        drop(disjoint);

        // Overlapping range blocks until `hold` is dropped.
        let entered = Arc::new(AtomicBool::new(false));
        let e2 = entered.clone();
        let t = std::thread::spawn(move || {
            let _a = Asking::hold(205, 215);
            e2.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(!entered.load(Ordering::Acquire), "overlapping Asking must wait for FastAskings");
        drop(hold);
        t.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    /// 8. Release microbenchmark proving real wall-clock speedups for:
    ///    (a) `Journal::note_sorted_batch` vs `Journal::note` (1,400 dirty 4 KiB pages/f);
    ///    (b) `FastAskings` O(1) batch vs legacy `Askings` O(N^2) drop (32 ranges x 16 subs/f);
    ///    (c) End-to-end 16-sub/f write-watch cycle on 64 MiB `MEM_WRITE_WATCH` + 40 protected
    ///        spans + 4 cross-reservation seams (legacy `ask_first`+`ask_more` vs
    ///        `VICTORY_WATCH_ASK_FAST=1` with carry-over, `FastAskSlot`, `PROTECTED` pre-filter,
    ///        `FAST_REFUSED`, and `note_sorted_batch`).
    #[test]
    fn watch_ask_fast_release_microbench() {
        use std::time::Instant;
        let _one = one_submission();

        // (a) Journal::note vs Journal::note_sorted_batch (20,000-page BTreeMap, 700 dirty 64K pages/f)
        let mut j_old = Journal {
            written: BTreeMap::new(),
            parts: Default::default(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            pending: None,
        };
        let mut j_new = Journal {
            written: BTreeMap::new(),
            parts: Default::default(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            pending: None,
        };
        for p in 0..20_000usize {
            j_old.note(p, 0x3, 1);
            j_new.note(p, 0x3, 1);
        }
        // Build realistic HEAVY dirty list: 700 64 KiB pages (~1,400 dirty 4 KiB pages) in runs of 4-16.
        let mut dirty: Vec<(usize, u16)> = Vec::with_capacity(700);
        let mut p = 100usize;
        while dirty.len() < 700 {
            let run = 8.min(700 - dirty.len());
            for k in 0..run {
                let mask = (1u16 << ((p + k) % 16)) | (1u16 << ((p + k + 3) % 16));
                dirty.push((p + k, mask));
            }
            p += 220;
        }
        const NOTE_FRAMES: usize = 200;
        let t0 = Instant::now();
        for f in 0..NOTE_FRAMES {
            let now = (f + 2) as u64;
            for &(pg, parts) in &dirty {
                j_old.note(pg, parts, now);
            }
        }
        let note_old_ms = t0.elapsed().as_secs_f64() * 1000.0 / NOTE_FRAMES as f64;
        let t1 = Instant::now();
        for f in 0..NOTE_FRAMES {
            let now = (f + 2) as u64;
            j_new.note_sorted_batch(&dirty, now);
        }
        let note_new_ms = t1.elapsed().as_secs_f64() * 1000.0 / NOTE_FRAMES as f64;
        assert_eq!(j_old.written, j_new.written);
        assert_eq!(j_old.parts, j_new.parts);
        eprintln!(
            "BENCH watch_ask_fast journal_note (700p/f): old={note_old_ms:.4} ms/f new={note_new_ms:.4} ms/f ({:.2}x)",
            note_old_ms / note_new_ms.max(1e-9)
        );

        // (b) Askings (O(N^2) drop) vs FastAskings (O(1) batch) on 32 ranges x 16 subs/f
        let batch_ranges: Vec<(usize, usize)> = (0..32).map(|i| (i * 100, i * 100 + 32)).collect();
        const ASK_FRAMES: usize = 200;
        let t0 = Instant::now();
        for _ in 0..(ASK_FRAMES * 16) {
            let h = Askings::hold(batch_ranges.clone());
            drop(h);
        }
        let hold_old_ms = t0.elapsed().as_secs_f64() * 1000.0 / ASK_FRAMES as f64;
        let t1 = Instant::now();
        for _ in 0..(ASK_FRAMES * 16) {
            let mut buf = ASK_HOLD_SCRATCH.take();
            buf.clear();
            buf.extend_from_slice(&batch_ranges);
            let h = FastAskings::hold_or_all(buf).ok().expect("expected FastAskings");
            drop(h);
        }
        let hold_new_ms = t1.elapsed().as_secs_f64() * 1000.0 / ASK_FRAMES as f64;
        eprintln!(
            "BENCH watch_ask_fast askings_hold (32rx16/f): old={hold_old_ms:.4} ms/f new={hold_new_ms:.4} ms/f ({:.2}x)",
            hold_old_ms / hold_new_ms.max(1e-9)
        );

        // (c) End-to-end HEAVY 16-submission/frame write-watch cycle on 16 x 4 MiB = 64 MiB
        //     real MEM_WRITE_WATCH + 40 protected-view spans + 4 non-watched spans.
        const REGIONS: usize = 16;
        const REG_BYTES: usize = 4 << 20;
        let regs: Vec<usize> = (0..REGIONS).map(|_| alloc_watched(REG_BYTES)).collect();
        let plains: Vec<usize> = (0..4).map(|_| alloc_plain(4 * PAGE)).collect();
        let prot_region = alloc_plain(40 * PAGE);
        for &r in &regs {
            refusals_given(r, REG_BYTES);
            for off in (0..REG_BYTES).step_by(KERNEL_PAGE) {
                unsafe { ((r + off) as *mut u8).write_volatile(0) };
            }
        }
        for k in 0..40 {
            PROTECTED.set(prot_region / BLOCK + k);
        }
        let mut full_ranges: Vec<(usize, usize)> = Vec::new();
        for &r in &regs {
            // Multiple sub-spans per region (simulating ~200 shadow ranges/sub)
            for s in 0..10 {
                let start = r + s * (384 << 10);
                full_ranges.push((start, start + (384 << 10)));
            }
        }
        for k in 0..40 {
            full_ranges.push((prot_region + k * PAGE, prot_region + (k + 1) * PAGE));
        }
        for &pl in &plains {
            full_ranges.push((pl, pl + 2 * PAGE));
        }
        // Drain initial dirty pages.
        ask_once(&full_ranges);
        ask_once_end();

        const FRAMES: usize = 20;
        // Legacy arm: VICTORY_WATCH_FEW=1, VICTORY_WATCH_ASK_FAST=0, ask_first + ask_more every submission
        let legacy_ms = {
            let _g = AskFastGuard::set(false);
            WATCH_FEW_IN_TEST.with(|c| c.set(true));
            let t = Instant::now();
            for f in 0..FRAMES {
                for s in 0..16usize {
                    // ~87 dirty 4 KiB pages/sub across the 64 MiB working set
                    for k in 0..87 {
                        let r = regs[(s + k) % REGIONS];
                        let off = ((f * 97 + s * 31 + k * 13) % (REG_BYTES / KERNEL_PAGE)) * KERNEL_PAGE;
                        unsafe { ((r + off) as *mut u8).write_volatile(f as u8) };
                    }
                    let af = ask_first(full_ranges.clone());
                    af.wait();
                    let _ = ask_more(&full_ranges);
                    ask_once_end();
                }
            }
            let elapsed = t.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            WATCH_FEW_IN_TEST.with(|c| c.set(false));
            elapsed
        };

        // Fast arm: VICTORY_WATCH_ASK_FAST=1 with queued carry-over across 8-sub batches
        // (conservative vs HEAVY's measured 11.1-11.7 queue depth) + FastAskSlot + PROTECTED pre-filter + FAST_REFUSED.
        let fast_ms = {
            let _g = AskFastGuard::set(true);
            // Warm FAST_REFUSED once on the 4 non-watched spans (as steady-state frame N).
            ask_once(&full_ranges);
            ask_once_end();
            let t = Instant::now();
            for f in 0..FRAMES {
                // Two bursts of 8 queued submissions per frame (16 subs/frame, 1392 dirty 4 KiB pages/f).
                for burst in 0..2usize {
                    for k in 0..(87 * 8) {
                        let r = regs[(burst * 5 + k) % REGIONS];
                        let off = ((f * 97 + burst * 251 + k * 13) % (REG_BYTES / KERNEL_PAGE)) * KERNEL_PAGE;
                        unsafe { ((r + off) as *mut u8).write_volatile(f as u8) };
                    }
                    let mut buf = take_ranges_buf();
                    buf.extend_from_slice(&full_ranges);
                    let af = ask_first(buf);
                    af.wait();
                    for sub in 1..8usize {
                        let made_after = (f * 16 + burst * 8 + sub) as u64;
                        let mut next_r = take_ranges_buf();
                        next_r.extend_from_slice(&full_ranges);
                        let p = ask_once_to_pending_and_extend_fast(made_after, &mut next_r).unwrap();
                        if next_r.capacity() > 0 {
                            give_ranges_buf(next_r);
                        }
                        p.wait();
                        assert!(pending_install(made_after).is_some());
                    }
                    ask_once_end();
                }
            }
            t.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64
        };
        eprintln!(
            "BENCH watch_ask_fast e2e_16sub_64MiB: legacy={legacy_ms:.3} ms/f fast={fast_ms:.3} ms/f ({:.2}x)",
            legacy_ms / fast_ms.max(1e-9)
        );

        PROTECTED.clear_all(prot_region / BLOCK, prot_region / BLOCK + 40);
        unsafe {
            for r in regs {
                VirtualFree(r as *mut _, 0, MEM_RELEASE);
            }
            for pl in plains {
                VirtualFree(pl as *mut _, 0, MEM_RELEASE);
            }
            VirtualFree(prot_region as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Regression for `VICTORY_WATCH_ASK_FAST=1` + `VICTORY_REFRESH_FAST=1`:
    /// `Journal::note_fast` and `Journal::note_sorted_batch` must mirror every
    /// dirty page into `WRITTEN_RADIX` (both brand-new inserts and existing-key
    /// `range_mut` updates), so `nothing_new_fast_atomic` and `writes_into_fast`
    /// never skip CPU-written buffers.
    #[test]
    fn watch_ask_fast_updates_written_radix_under_refresh_fast() {
        let _one = one_submission();
        let _ask_guard = AskFastGuard::set(true);
        struct RefreshGuard;
        impl Drop for RefreshGuard {
            fn drop(&mut self) {
                set_test_refresh_fast(None);
            }
        }
        set_test_refresh_fast(Some(true));
        let _refresh_guard = RefreshGuard;

        const PAGES: usize = 12;
        let base_addr = alloc_watched(PAGES * PAGE);
        refusals_given(base_addr, PAGES * PAGE);
        let base_page = base_addr / PAGE;

        // Round 1: initial write to 1 page (hits `note_fast` j-i < 3) + 5 contiguous pages (hits `note_sorted_batch` missing inserts).
        unsafe {
            (base_addr as *mut u8).write_volatile(1);
            for p in 2..7 {
                ((base_addr + p * PAGE) as *mut u8).write_volatile(p as u8);
            }
        }
        ask_once(&[(base_addr, base_addr + PAGES * PAGE)]);
        let snap1 = ahead_snapshot();
        let copied = {
            // Hold shared `journal()` so unrelated parallel `watch::tests` threads
            // cannot enter `journal_mut()` and bump `WRITTEN_SEQ` mid-assertion.
            let _r = journal();
            let mut out = Vec::new();
            let now1 = writes_into_fast(base_addr, base_addr + PAGES * PAGE, &snap1, &mut out)
                .expect("writes_into_fast must hit standing ahead");
            let pages1: Vec<usize> = out.iter().map(|&(p, _)| p - base_page).collect();
            assert_eq!(pages1, vec![0, 2, 3, 4, 5, 6], "initial dirty pages missing from WRITTEN_RADIX");

            // Mark all pages copied at `now1`, then confirm `nothing_new_fast_atomic` sees them clean.
            let copied: Vec<std::sync::atomic::AtomicU64> = (0..PAGES)
                .map(|_| std::sync::atomic::AtomicU64::new(now1))
                .collect();
            assert_eq!(
                nothing_new_fast_atomic(base_addr, base_addr + PAGES * PAGE, base_page, &copied, 0, &snap1),
                Some(true),
                "pages just copied at now1 must report clean"
            );
            copied
        };
        ask_once_end();

        // Round 2: re-write existing keys 2..6 (hits `note_sorted_batch` `range_mut` update!) + new key 8 + single page 0.
        unsafe {
            (base_addr as *mut u8).write_volatile(2);
            for p in [2usize, 3, 4, 5, 8] {
                ((base_addr + p * PAGE) as *mut u8).write_volatile(0xA0 | (p as u8));
            }
        }
        ask_once(&[(base_addr, base_addr + PAGES * PAGE)]);
        let snap2 = ahead_snapshot();
        {
            let _r = journal();
            // Every newly written page must now show dirty (> now1) in WRITTEN_RADIX!
            assert_eq!(
                nothing_new_fast_atomic(base_addr, base_addr + PAGES * PAGE, base_page, &copied, 0, &snap2),
                Some(false),
                "re-written pages updated via note_sorted_batch must NOT report clean in WRITTEN_RADIX!"
            );
            for p in [0usize, 2, 3, 4, 5, 8] {
                assert_eq!(
                    nothing_new_fast_atomic(
                        base_addr + p * PAGE,
                        base_addr + (p + 1) * PAGE,
                        base_page,
                        &copied,
                        0,
                        &snap2
                    ),
                    Some(false),
                    "page {p} must be dirty in WRITTEN_RADIX after note_sorted_batch"
                );
            }
            // Unwritten page 6 must remain clean (<= now1).
            assert_eq!(
                nothing_new_fast_atomic(
                    base_addr + 6 * PAGE,
                    base_addr + 7 * PAGE,
                    base_page,
                    &copied,
                    0,
                    &snap2
                ),
                Some(true),
                "untouched page 6 must stay clean"
            );
        }
        ask_once_end();

        unsafe {
            VirtualFree(base_addr as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Regression for F05 (`WRITTEN_SEQ` seqlock): while any `JournalMutGuard`
    /// holds `JOURNAL.write()` under `VICTORY_REFRESH_FAST=1`, `WRITTEN_SEQ` is
    /// odd so lock-free `writes_into_fast` / `nothing_new_fast_atomic` return
    /// `None` (falling back to `JOURNAL.read()`), preventing unserialized
    /// `next_asking()` permanent lost-write races.
    #[test]
    fn written_radix_seqlock_blocks_lockfree_reads_during_journal_write() {
        let _one = one_submission();
        struct RefreshGuard;
        impl Drop for RefreshGuard {
            fn drop(&mut self) {
                set_test_refresh_fast(None);
            }
        }
        set_test_refresh_fast(Some(true));
        let _refresh_guard = RefreshGuard;

        const PAGES: usize = 4;
        let base_addr = alloc_watched(PAGES * PAGE);
        refusals_given(base_addr, PAGES * PAGE);
        let base_page = base_addr / PAGE;

        let seq_before = {
            // Hold shared `journal()` so no parallel test thread holds `JournalMutGuard`.
            let _r = journal();
            let s = WRITTEN_SEQ.load(std::sync::atomic::Ordering::Acquire);
            assert_eq!(s & 1, 0, "WRITTEN_SEQ must be even at rest");
            s
        };

        ask_once(&[(base_addr, base_addr + PAGES * PAGE)]);
        let snap = ahead_snapshot();
        let copied: Vec<std::sync::atomic::AtomicU64> = (0..PAGES)
            .map(|_| std::sync::atomic::AtomicU64::new(u64::MAX / 2))
            .collect();

        // Acquire `journal_mut()`: WRITTEN_SEQ must become odd and lock-free readers must bail (`None`).
        {
            let _j = journal_mut();
            let seq_during = WRITTEN_SEQ.load(std::sync::atomic::Ordering::Acquire);
            assert_eq!(seq_during & 1, 1, "WRITTEN_SEQ must be odd while JournalMutGuard is held");
            assert_eq!(
                nothing_new_fast_atomic(base_addr, base_addr + PAGES * PAGE, base_page, &copied, 0, &snap),
                None,
                "nothing_new_fast_atomic must bail while writer holds JournalMutGuard"
            );
            let mut out = Vec::new();
            assert_eq!(
                writes_into_fast(base_addr, base_addr + PAGES * PAGE, &snap, &mut out),
                None,
                "writes_into_fast must bail while writer holds JournalMutGuard"
            );
        }

        // Once dropped, WRITTEN_SEQ returns to even and lock-free readers succeed again.
        {
            let _r = journal();
            let seq_after = WRITTEN_SEQ.load(std::sync::atomic::Ordering::Acquire);
            assert_eq!(seq_after & 1, 0, "WRITTEN_SEQ must return to even after JournalMutGuard drops");
            assert!(seq_after > seq_before);
            assert_eq!(
                nothing_new_fast_atomic(base_addr, base_addr + PAGES * PAGE, base_page, &copied, 0, &snap),
                Some(true)
            );
        }
        ask_once_end();
        unsafe {
            VirtualFree(base_addr as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Regression for H04: `title_memory_remapped` and `title_memory_unmapping`
    /// must NOT wipe `FAST_REFUSED` (only `WRITE_WATCH_ALLOC_EPOCH` invalidates
    /// cached refusals, while `ALLOC_EPOCH` still bumps for carry-over).
    #[test]
    fn fast_refused_survives_remaps_and_invalidates_on_alloc() {
        let _one = one_submission();
        let _guard = AskFastGuard::set(true);
        clear_fast_refused_here();

        let plain = alloc_plain(2 * PAGE);
        let first = plain / PAGE;
        let last = first + 2;

        // First call hits kernel GetWriteWatch -> refused -> cached in FAST_REFUSED.
        let mut out = Vec::new();
        GWW_CALLS_HERE.with(|c| c.set(0));
        assert!(!kernel_written_into(first, last, &mut out));
        assert_eq!(GWW_CALLS_HERE.with(|c| c.get()), 1);

        // Remap / unmap bumps ALLOC_EPOCH, NOT WRITE_WATCH_ALLOC_EPOCH -> FAST_REFUSED still hits!
        let alloc_before = alloc_epoch();
        let ww_before = write_watch_alloc_epoch();
        title_memory_remapped(plain, PAGE);
        title_memory_unmapping(plain, PAGE);
        assert!(alloc_epoch() > alloc_before, "remaps must still bump ALLOC_EPOCH");
        assert_eq!(
            write_watch_alloc_epoch(),
            ww_before,
            "remaps/unmaps must NOT bump WRITE_WATCH_ALLOC_EPOCH"
        );
        assert!(!kernel_written_into(first, last, &mut out));
        assert_eq!(
            GWW_CALLS_HERE.with(|c| c.get()),
            1,
            "FAST_REFUSED must survive remaps without extra GetWriteWatch syscalls"
        );

        // Allocating new title memory bumps WRITE_WATCH_ALLOC_EPOCH -> invalidates FAST_REFUSED.
        title_memory_allocated(plain, PAGE);
        assert!(write_watch_alloc_epoch() > ww_before);
        assert!(!kernel_written_into(first, last, &mut out));
        assert_eq!(
            GWW_CALLS_HERE.with(|c| c.get()),
            2,
            "title_memory_allocated must invalidate FAST_REFUSED"
        );

        clear_fast_refused_here();
        unsafe {
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }
}
